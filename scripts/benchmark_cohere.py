"""Score Cohere Transcribe on every prepared official Mixat test clip.

Companion to scripts/benchmark_asr_full.py: same clips, same per-clip JSONL
record (alignment counts, timing), so scripts/analyze_asr_benchmark.py can put
it beside the Whisper runs. Decoding is greedy with a 256-token limit.

Cohere Transcribe has no language detection; the decoder is conditioned on one
pre-specified language. Mixat is Arabic-dominant (1455/1584 test clips are
Arabic-heavy), so "ar" is the default, and the condition name records it.
Punctuation is disabled: scoring strips it anyway, and the card says
punctuation=False gives the plain transcript.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import torch
from transformers import AutoProcessor, CohereAsrForConditionalGeneration

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from full_sight.eval.dataset import load_manifest  # noqa: E402
from full_sight.eval.metrics import wer  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from benchmark_asr_full import DTYPES, char_counts, mps_bytes  # noqa: E402

MODELS = {"cohere": "CohereLabs/cohere-transcribe-03-2026",
          "cohere-arabic": "CohereLabs/cohere-transcribe-arabic-07-2026"}
# Manifests were written before the repo moved out of "Project code".
OLD_ROOT = ROOT.parent / "Project code"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(ROOT / "data/mixat/manifest.jsonl"))
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--language", default="ar")
    ap.add_argument("--dtype", choices=DTYPES, default="float16")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "data/experiments/full-test")
    ap.add_argument("--limit", type=int, default=0, help="debug only: score the first N clips")
    args = ap.parse_args()

    name = f"{args.model}-{args.language}"
    out = args.output_dir / f"{name}-{args.dtype}{'-limit' if args.limit else ''}.jsonl"
    meta_path = out.with_suffix(".meta.json")
    rows = load_manifest(args.manifest, split="test")
    for r in rows:
        if not r.audio.exists() and str(r.audio).startswith(str(OLD_ROOT)):
            r.audio = ROOT / r.audio.relative_to(OLD_ROOT)
    if args.limit:
        rows = rows[: args.limit]
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text().splitlines() if line.strip()}
    todo = [r for r in rows if r.id not in done]
    print(f"{name}/{args.dtype}: {len(done)} done, {len(todo)} to score", flush=True)
    if not todo:
        return

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = DTYPES[args.dtype]
    t0 = time.monotonic()
    processor = AutoProcessor.from_pretrained(MODELS[args.model])
    model = CohereAsrForConditionalGeneration.from_pretrained(MODELS[args.model], dtype=dtype)
    model.to(device).eval()
    load_seconds = time.monotonic() - t0

    def transcribe(audio) -> str:
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt",
                           language=args.language, punctuation=False)
        chunks = inputs.pop("audio_chunk_index", None)
        inputs = inputs.to(device)
        inputs["input_features"] = inputs["input_features"].to(dtype)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=256, num_beams=1, do_sample=False)
        if chunks is not None and len(chunks) > 1:
            return processor.decode(ids, skip_special_tokens=True, audio_chunk_index=chunks,
                                    language=args.language)[0].strip()
        return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    transcribe(todo[0].load_audio())  # warm-up, untimed and unrecorded
    peak_mps = mps_bytes()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        for n, row in enumerate(todo, 1):
            audio = row.load_audio()
            if device == "mps":
                torch.mps.synchronize()
            start = time.monotonic()
            hypothesis = transcribe(audio)
            if device == "mps":
                torch.mps.synchronize()
            seconds = time.monotonic() - start
            peak_mps = max(peak_mps, mps_bytes())
            w = wer(row.reference, hypothesis)
            rec = {"id": row.id, "meeting": row.meeting, "variety": row.variety,
                   "audio_seconds": len(audio) / 16000, "seconds": seconds,
                   "reference": row.reference, "hypothesis": hypothesis,
                   "w_sub": w.substitutions, "w_del": w.deletions, "w_ins": w.insertions,
                   "w_ref": w.reference_length, **char_counts(row.reference, hypothesis)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0 or n == len(todo):
                print(f"{len(done) + n}/{len(rows)}", flush=True)

    meta = {"model": MODELS[args.model], "condition": name, "dtype": args.dtype, "device": device,
            "decoding": {"num_beams": 1, "do_sample": False, "max_new_tokens": 256,
                         "language": args.language, "punctuation": False},
            "load_seconds_last_session": load_seconds,
            "peak_mps_driver_bytes_last_session": peak_mps,
            "peak_process_rss_bytes_last_session": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "torch": torch.__version__, "clips_in_manifest_test": len(rows)}
    meta_path.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
