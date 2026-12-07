"""Apply the Whisper development gate to Cohere Transcribe models.

The same held-out set and rule that selected the Whisper Turbo checkpoint
(scripts/run_mixat_large_experiment.py, --clean-dev): 150 evenly spaced clips from
training episodes TheDirection_6 and TheDirection_7, keeping clips at >= 0.8
words/s, scored by greedy decoding. A candidate is accepted when it cuts WER by at
least 25% relative to the unadapted base model and cuts short no more than 4% of
transcripts (hypothesis under half the reference length). The candidate must have
been trained with those episodes held out (train_cohere --exclude-meetings).

    python scripts/cohere_dev_gate.py --manifest data/mixat/manifest.jsonl \\
        --base CohereLabs/cohere-transcribe-arabic-07-2026 \\
        --candidate models/cohere-transcribe-arabic-mixat-decoder-holdout \\
        --output data/experiments/cohere-dev-gate
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from full_sight.eval.dataset import load_manifest  # noqa: E402
from full_sight.eval.metrics import ErrorRate, wer  # noqa: E402

DEV_MEETINGS = ("TheDirection_6", "TheDirection_7")
DEV_LIMIT = 150
MIN_WORDS_PER_SECOND = 0.8
MIN_RELATIVE_GAIN = 0.25
MAX_TRUNCATED = 0.04


def dev_rows(manifest: str) -> list:
    rows = [r for r in load_manifest(manifest, split="train") if r.meeting in DEV_MEETINGS]
    rows = [r for r in rows if len(r.reference.split()) >= MIN_WORDS_PER_SECOND * r.extra["duration"]]
    if not rows:
        raise SystemExit("no development clips found")
    idx = np.linspace(0, len(rows) - 1, min(DEV_LIMIT, len(rows)), dtype=int)
    return [rows[int(i)] for i in idx]


def score(model_id: str, rows: list, out: Path) -> dict:
    from transformers import AutoProcessor, CohereAsrForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_id)
    model = CohereAsrForConditionalGeneration.from_pretrained(model_id, dtype=torch.float16).to("cuda").eval()
    total, records, t0 = ErrorRate(), [], time.monotonic()
    for row in rows:
        inputs = processor(row.load_audio(), sampling_rate=16000, return_tensors="pt", language="ar")
        inputs.to("cuda", dtype=torch.float16)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=448, num_beams=1, do_sample=False)
        text = processor.decode(ids, skip_special_tokens=True)
        hyp = (text[0] if isinstance(text, list) else text).strip()
        e = wer(row.reference, hyp)
        total = total + e
        records.append({"id": row.id, "reference": row.reference, "hypothesis": hyp, "wer": e.rate})
    truncated = sum(len(r["hypothesis"]) < 0.5 * len(r["reference"].strip()) for r in records) / len(records)
    result = {"model": model_id, "clips": len(records), "wer": total.rate, "truncated_rate": truncated,
              "seconds": time.monotonic() - t0, "records": records}
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    info = json.loads((Path(args.candidate) / "training_info.json").read_text())
    if not set(DEV_MEETINGS) <= set(info.get("held_out_meetings", [])):
        raise SystemExit(f"candidate was not trained with {DEV_MEETINGS} held out")
    rows = dev_rows(args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    base = score(args.base, rows, args.output / "dev-baseline.json")
    cand = score(args.candidate, rows, args.output / "dev-candidate.json")
    gain = 1 - cand["wer"] / base["wer"]
    accepted = gain >= MIN_RELATIVE_GAIN and cand["truncated_rate"] <= MAX_TRUNCATED
    decision = {
        "policy": f"accept when dev WER improves >= {MIN_RELATIVE_GAIN:.0%} relative and <= "
                  f"{MAX_TRUNCATED:.0%} of transcripts are cut short (same rule as the Whisper gate)",
        "dev_meetings": DEV_MEETINGS, "dev_clips": len(rows), "min_words_per_second": MIN_WORDS_PER_SECOND,
        "baseline": {"model": args.base, "wer": base["wer"], "truncated_rate": base["truncated_rate"]},
        "candidate": {"model": args.candidate, "wer": cand["wer"], "truncated_rate": cand["truncated_rate"]},
        "relative_gain": gain, "result": "accepted" if accepted else "rejected",
    }
    (args.output / "gate.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
