"""Adapt Whisper Large-v3 to Mixat, escalating trainable parameters only if needed.

Requires scripts/prepare_mixat.py first. Stages, in order:

  1. lora-qv     LoRA r=32 on attention q/v                    (~1% of weights)
  2. lora-all    LoRA r=64 on every attention and MLP linear  (~5%)
  3. decoder     full decoder fine-tune, encoder frozen        (~59%)
  4. decoder-joined  as decoder, on back-to-back training clips joined up to
                 JOIN_SECONDS, so training lengths match the test clips
  5. decoder-joined-clean  as decoder-joined, after dropping clips whose transcript
                 covers only part of the audio (under MIN_WORDS_PER_SECOND)

--clean-dev applies that same filter to the held-out gate, in its own experiment
directory: the partial transcripts otherwise count correct words as insertions.

--base-model runs the same plan on another Whisper checkpoint (e.g. Large-v3
Turbo) in its own experiment and model directories; --keep-going trains every
listed stage instead of stopping at the first accepted one.

A stage is accepted when it trains cleanly, cuts held-out WER by at least
MIN_RELATIVE_GAIN against unadapted Large-v3, and does not cut transcripts short
(MAX_TRUNCATED); otherwise the next stage runs. The gate is scored by the same
greedy decoding as the test benchmark, on whole training episodes held out from
training (the same ones for every stage) — never on the test set. The first
accepted stage is chosen, or the lowest held-out WER if none is accepted. Every
trained stage is then scored on the same 64 official test utterances as the
Whisper Small experiment, so the numbers are directly comparable.

Writes status.json and per-stage logs, and never changes the live app's settings.

    python scripts/run_mixat_large_experiment.py                      # all stages
    python scripts/run_mixat_large_experiment.py --stages lora-all,decoder
    python scripts/run_mixat_large_experiment.py --report-only
    python scripts/run_mixat_large_experiment.py --base-model openai/whisper-large-v3-turbo \
        --stages decoder,decoder-joined --keep-going
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data/mixat/manifest.jsonl"
BASE = "openai/whisper-large-v3"
RUN = ROOT / "data/experiments/mixat-whisper-large-v3"
"""Both reset by --base-model."""
SMALL_COMPARISON = ROOT / "data/experiments/mixat-whisper-small/comparison.json"
MIN_RELATIVE_GAIN = 0.25
"""Whisper Small gained 45% relative WER from one Mixat epoch; a large model
adapted on the same data should manage at least this much."""
MAX_TRUNCATED = 0.04
"""Share of held-out utterances whose transcript is under half the reference
length. Unadapted Large-v3 sits at 2.7%; LoRA q/v reached 5.3% here and 23% on
the test podcast, so stopping early is the failure this guards against."""
DEV_MEETINGS = "TheDirection_6,TheDirection_7"
"""The episodes train_whisper holds out (build_splits, group_by=meeting, seed 13)."""
DEV_LIMIT = 150
JOIN_SECONDS = 20
MIN_WORDS_PER_SECOND = 0.8
"""Every Mixat test clip runs at >= 1.03 words/s; 11% of training clips fall
under 0.8, down to one word for 16 s of speech."""
DEV_FILTER: list[str] = []
"""Set by --clean-dev."""
"""Mixat test clips run 9.6-20.4 s (10th-99th percentile); training clips are
joined up to the top of that range rather than Whisper's full 30 s window."""

STAGES = {
    "lora-qv": ["--lora", "--lora-r", "32", "--lora-targets", "q_proj,v_proj", "--lr", "5e-4"],
    "lora-all": ["--lora", "--lora-r", "64", "--lr", "2e-4",
                 "--lora-targets", "q_proj,k_proj,v_proj,out_proj,fc1,fc2"],
    "decoder": ["--freeze-encoder", "--lr", "1e-5"],
    "decoder-joined": ["--freeze-encoder", "--lr", "1e-5", "--join-seconds", str(JOIN_SECONDS)],
    "decoder-joined-clean": ["--freeze-encoder", "--lr", "1e-5", "--join-seconds", str(JOIN_SECONDS),
                             "--min-words-per-second", str(MIN_WORDS_PER_SECOND)],
}
COMMON = ["--manifest", str(MANIFEST), "--epochs", "2",
          "--batch-size", "8", "--grad-accum", "1", "--warmup", "50",
          "--save-steps", "100", "--group-by", "meeting", "--seed", "13"]
ENV = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")


def model_dir(stage: str) -> Path:
    return ROOT / f"models/{BASE.rsplit('/', 1)[-1]}-mixat-{stage}"


def main():
    global BASE, RUN, DEV_FILTER
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--base-model", default=BASE)
    ap.add_argument("--keep-going", action="store_true",
                    help="train every listed stage, even after one is accepted")
    ap.add_argument("--clean-dev", action="store_true",
                    help=f"score the gate only on held-out clips at >= {MIN_WORDS_PER_SECOND} words/s")
    args = ap.parse_args()
    BASE = args.base_model
    RUN = ROOT / f"data/experiments/mixat-{BASE.rsplit('/', 1)[-1]}{'-cleandev' if args.clean_dev else ''}"
    if args.clean_dev:
        DEV_FILTER = ["--min-words-per-second", str(MIN_WORDS_PER_SECOND)]
    RUN.mkdir(parents=True, exist_ok=True)

    status_path = RUN / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {"stages": {}}
    status.update(pid=os.getpid(), resumed=datetime.now(UTC).isoformat(), base_model=BASE,
                  manifest=str(MANIFEST),
                  policy=f"accept when held-out WER improves >= {MIN_RELATIVE_GAIN:.0%} relative and "
                         f"<= {MAX_TRUNCATED:.0%} of transcripts are cut short; test sample used only "
                         "for the final report")

    def update(stage, **values):
        status.update(stage=stage, updated=datetime.now(UTC).isoformat(), **values)
        temporary = RUN / "status.tmp"
        temporary.write_text(json.dumps(status, indent=2, ensure_ascii=False))
        temporary.replace(status_path)
        print(json.dumps({k: v for k, v in status.items() if k != "stages"}), flush=True)

    if not args.report_only:
        stages = [s for s in args.stages.split(",") if s]
        if unknown := set(stages) - set(STAGES):
            raise SystemExit(f"unknown stages: {sorted(unknown)}")
        provenance = json.loads((MANIFEST.parent / "provenance.json").read_text())
        if provenance["feasibility_subset"]:
            raise ValueError("full dataset required")
        (RUN / "run_plan.json").write_text(json.dumps(
            {"base_model": BASE, "stages": {s: STAGES[s] for s in stages}, "common": COMMON,
             "join_seconds": JOIN_SECONDS, "dev_filter": DEV_FILTER, "min_relative_gain": MIN_RELATIVE_GAIN,
             "max_truncated": MAX_TRUNCATED, "dev_meetings": DEV_MEETINGS, "dev_limit": DEV_LIMIT,
             "data": provenance, "python": sys.version}, indent=2))

        baseline = dev_score("baseline", BASE, update)
        status["baseline_dev"] = baseline
        for name in stages:
            out = model_dir(name)
            if not (out / "training_info.json").exists():
                if out.exists():
                    raise ValueError(f"Refusing to overwrite incomplete model directory: {out}")
                update(name, state="training")
                code = run(f"train-{name}", ["-m", "full_sight.finetune.train_whisper", *COMMON,
                                             "--base-model", BASE, *STAGES[name], "--output", str(out)])
                if code or not (out / "training_info.json").exists():
                    status["stages"][name] = {"result": "failed", "returncode": code}
                    update(name, state="failed; escalating")
                    continue

            info = json.loads((out / "training_info.json").read_text())
            loss = info["metrics"].get("train_loss")
            dev = dev_score(name, str(out), update)
            gain = (baseline["wer"] - dev["wer"]) / baseline["wer"]
            healthy = loss is not None and math.isfinite(loss)
            passed = healthy and gain >= MIN_RELATIVE_GAIN and dev["truncated_rate"] <= MAX_TRUNCATED
            status["stages"][name] = {
                "model": str(out), "trainable_parameters": info["trainable_parameters"],
                "train_loss": loss,
                "trainer_dev_wer_by_epoch": [h["eval_wer"] for h in info["eval_history"]],
                "dev_wer": dev["wer"], "dev_truncated_rate": dev["truncated_rate"],
                "relative_gain": gain,
                "result": "accepted" if passed else ("insufficient" if healthy else "unhealthy"),
            }
            if passed and not args.keep_going:
                break
            update(name, state=status["stages"][name]["result"] + ("; continuing" if args.keep_going else "; escalating"))

        trained = {n: s for n, s in status["stages"].items() if s.get("result") in ("accepted", "insufficient")}
        if not trained:
            update("complete", state="failed", reason="no stage trained successfully")
            raise SystemExit(1)
        accepted = [n for n in STAGES if trained.get(n, {}).get("result") == "accepted"]
        chosen = accepted[0] if accepted else min(trained, key=lambda n: trained[n]["dev_wer"])
        status["chosen"] = {"stage": chosen, "accepted": bool(accepted), "model": str(model_dir(chosen))}
    report(status, update)


def run(stage, command) -> int:
    with (RUN / f"{stage}.log").open("w") as log:
        return subprocess.run([sys.executable, "-u", *command], cwd=ROOT, env=ENV,
                              stdout=log, stderr=subprocess.STDOUT).returncode


def benchmark(label: str, model: str, update, *extra: str) -> dict:
    out = RUN / f"{label}.json"
    if not out.exists():
        update(label, state="running")
        code = run(label, ["scripts/benchmark_mixat.py", "--manifest", str(MANIFEST),
                           "--model", model, "--output", str(out), *extra])
        if code:
            update(label, state="failed", returncode=code)
            raise SystemExit(code)
    return json.loads(out.read_text())


def dev_score(label: str, model: str, update) -> dict:
    result = benchmark(f"dev-{label}", model, update, "--split", "train",
                       "--meetings", DEV_MEETINGS, "--limit", str(DEV_LIMIT), *DEV_FILTER)
    return {"wer": result["wer"]["wer"], "truncated_rate": result["truncated_rate"]}


def report(status, update):
    """Score unadapted Large-v3 and every trained stage on the fixed test sample."""
    results = {"baseline": benchmark("test-baseline", BASE, update, "--limit", "64")}
    for name, stage in status["stages"].items():
        if stage.get("result") in ("accepted", "insufficient"):
            results[name] = benchmark(f"test-{name}", stage["model"], update, "--limit", "64")
    ids = [r["id"] for r in results["baseline"]["records"]]
    assert all([r["id"] for r in res["records"]] == ids for res in results.values())

    def truncated(res):
        return sum(len(r["hypothesis"].strip()) < 0.5 * len(r["reference"].strip())
                   for r in res["records"]) / len(res["records"])

    comparison = {
        "utterances": len(ids), "chosen_stage": status["chosen"]["stage"],
        "test": {label: {"wer": res["wer"]["wer"], "mean_utterance_cer": res["mean_utterance_cer"],
                         "truncated_rate": truncated(res)} for label, res in results.items()},
        "limitation": "64-utterance official test sample; no meeting evaluation or independent speaker audit",
    }
    if SMALL_COMPARISON.exists():
        small = json.loads(SMALL_COMPARISON.read_text())
        comparison["test"]["small-mixat"] = {"wer": small["adapted_wer"],
                                             "mean_utterance_cer": small["adapted_mean_utterance_cer"]}
    (RUN / "comparison.json").write_text(json.dumps(comparison, indent=2))
    update("complete", state="completed", comparison=comparison)


if __name__ == "__main__":
    main()
