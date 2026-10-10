"""Run baseline -> fixed one-epoch adaptation -> identical held-out evaluation.

Requires scripts/prepare_mixat.py first. Writes status.json and separate stage
logs, stops on failure, and never changes the live application's model settings.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "data/experiments/mixat-whisper-small"
MODEL = ROOT / "models/whisper-small-mixat"
MANIFEST = ROOT / "data/mixat/manifest.jsonl"


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    status = {"pid": os.getpid(), "started": datetime.now(UTC).isoformat(),
              "model_output": str(MODEL), "manifest": str(MANIFEST),
              "policy": "one epoch, no validation or checkpoint selection; test sample never used to tune",
              "benchmark_samples": 64}

    def update(stage, **values):
        status.update(stage=stage, updated=datetime.now(UTC).isoformat(), **values)
        temporary = RUN / "status.tmp"
        temporary.write_text(json.dumps(status, indent=2))
        temporary.replace(RUN / "status.json")
        print(json.dumps(status), flush=True)

    provenance = json.loads((MANIFEST.parent / "provenance.json").read_text())
    if provenance["feasibility_subset"]:
        raise ValueError("full dataset required")
    if MODEL.exists():
        raise ValueError(f"Refusing to overwrite existing model directory: {MODEL}")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    stages = [
        ("baseline", ["scripts/benchmark_mixat.py", "--manifest", str(MANIFEST),
                      "--model", "openai/whisper-small", "--limit", "64",
                      "--output", str(RUN / "baseline.json")]),
        ("training", ["-m", "full_sight.finetune.train_whisper", "--manifest", str(MANIFEST),
                      "--no-validation", "--epochs", "1", "--batch-size", "8", "--grad-accum", "1",
                      "--lr", "1e-5", "--warmup", "25", "--save-steps", "100",
                      "--output", str(MODEL)]),
        ("adapted_evaluation", ["scripts/benchmark_mixat.py", "--manifest", str(MANIFEST),
                                "--model", str(MODEL), "--limit", "64",
                                "--output", str(RUN / "adapted.json")]),
    ]
    (RUN / "run_plan.json").write_text(json.dumps({"stages": stages, "data": provenance,
        "python": sys.version, "whisper_revision": "973afd24965f72e36ca33b3055d56a652f456b4d"}, indent=2))
    for stage, command in stages:
        update(stage, state="running")
        with (RUN / f"{stage}.log").open("w") as log:
            result = subprocess.run([sys.executable, "-u", *command], cwd=ROOT, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            update(stage, state="failed", returncode=result.returncode)
            raise SystemExit(result.returncode)
    baseline = json.loads((RUN / "baseline.json").read_text())
    adapted = json.loads((RUN / "adapted.json").read_text())
    assert [r["id"] for r in baseline["records"]] == [r["id"] for r in adapted["records"]]
    comparison = {"utterances": baseline["utterances"], "baseline_wer": baseline["wer"]["wer"],
                  "adapted_wer": adapted["wer"]["wer"],
                  "baseline_mean_utterance_cer": baseline["mean_utterance_cer"],
                  "adapted_mean_utterance_cer": adapted["mean_utterance_cer"],
                  "limitation": "64-utterance official test sample; no meeting evaluation or independent speaker audit"}
    (RUN / "comparison.json").write_text(json.dumps(comparison, indent=2))
    update("complete", state="completed", comparison=comparison)


if __name__ == "__main__":
    main()
