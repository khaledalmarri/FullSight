"""Score a fixed evenly spaced held-out sample without changing training settings."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from full_sight.device import torch_device  # noqa: E402
from full_sight.eval.dataset import load_manifest  # noqa: E402
from full_sight.eval.metrics import ErrorRate, cer, wer  # noqa: E402
from full_sight.utils import dtype_kwarg  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=64)
    ap.add_argument("--split", default="test")
    ap.add_argument("--meetings", default=None,
                    help="comma-separated meetings to keep, e.g. episodes held out of training")
    ap.add_argument("--min-words-per-second", type=float, default=0,
                    help="skip clips whose transcript covers only part of the audio (0: keep all)")
    args = ap.parse_args()
    rows = load_manifest(args.manifest, split=args.split)
    if args.meetings:
        keep = set(args.meetings.split(","))
        rows = [r for r in rows if r.meeting in keep]
    if args.min_words_per_second:
        rows = [r for r in rows
                if len(r.reference.split()) >= args.min_words_per_second * r.extra["duration"]]
    if not rows or args.limit < 1:
        raise ValueError(f"need {args.split} recordings and a positive sample size")
    indices = np.linspace(0, len(rows) - 1, min(args.limit, len(rows)), dtype=int)
    processor = WhisperProcessor.from_pretrained(args.model, local_files_only=True)
    # fp32 explicitly: transformers v5 otherwise loads the checkpoint's own dtype
    # (fp16 for Large-v3), which mismatches the fp32 features and the other runs.
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, **dtype_kwarg(torch.float32))
    # fp32 everywhere, including CUDA, so scores stay comparable with the frozen sample.
    device = torch_device()
    model.to(device).eval()
    model.generation_config.language = None
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    total, records = ErrorRate(), []
    started = time.monotonic()
    for i in indices:
        row = rows[int(i)]
        inputs = processor(row.load_audio(), sampling_rate=16000, return_tensors="pt", return_attention_mask=True).to(device)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_length=448, num_beams=1, do_sample=False)
        hypothesis = processor.batch_decode(ids, skip_special_tokens=True)[0]
        score = wer(row.reference, hypothesis)
        total = total + score
        records.append({"id": row.id, "reference": row.reference, "hypothesis": hypothesis,
                        "wer": score.rate, "cer": cer(row.reference, hypothesis)})
        print(f"{len(records)}/{len(indices)} WER={total.rate:.4f}", flush=True)
    truncated = sum(len(r["hypothesis"].strip()) < 0.5 * len(r["reference"].strip()) for r in records)
    result = {"model": args.model, "manifest": args.manifest, "split": args.split,
              "meetings": args.meetings, "min_words_per_second": args.min_words_per_second,
              "truncated_rate": truncated / len(records),
              "selection": "evenly spaced indices in manifest test order; fixed before training",
              "utterances": len(records), "wer": total.to_dict(),
              "mean_utterance_cer": float(np.mean([r['cer'] for r in records])),
              "seconds": time.monotonic() - started, "records": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k != 'records'}), flush=True)


if __name__ == "__main__":
    main()
