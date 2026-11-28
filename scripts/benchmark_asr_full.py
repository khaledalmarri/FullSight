"""Score Whisper on every prepared official Mixat test clip (planner §15 step 2).

Unlike scripts/benchmark_mixat.py (the frozen 64-clip sample), this scores the
whole test split, records per-clip alignment counts for corpus WER/CER, timing,
real-time factor and memory, and runs at either precision so the deployed
float16 path can be compared with the float32 sample benchmark. Decoding is the
same for every Whisper condition: greedy, automatic language detection, transcribe
task. Cohere Transcribe models (model_type cohere_asr) have no language detection,
so they decode greedily with the language fixed to Arabic, which also covers the
English spans in code-switched speech.

Per-clip records are appended as JSONL, so an interrupted run resumes where it
stopped. Nothing here selects or tunes anything; analysis is a separate script.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoConfig, WhisperForConditionalGeneration, WhisperProcessor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from full_sight.device import peak_rss_bytes, torch_device  # noqa: E402
from full_sight.eval.dataset import load_manifest  # noqa: E402
from full_sight.eval.metrics import _levenshtein, normalise_for_scoring, wer  # noqa: E402
from full_sight.model_cache import local_model_path  # noqa: E402
from full_sight.utils import dtype_kwarg  # noqa: E402

MODELS = {"original": "openai/whisper-small", "adapted": str(ROOT / "models/whisper-small-mixat"),
          "large-v3": "openai/whisper-large-v3"}
DTYPES = {"float32": torch.float32, "float16": torch.float16}


def char_counts(reference: str, hypothesis: str) -> dict:
    """Character alignment counts on the scoring-normalised text, spaces removed."""
    ref = list(normalise_for_scoring(reference).replace(" ", ""))
    hyp = list(normalise_for_scoring(hypothesis).replace(" ", ""))
    e = _levenshtein(ref, hyp)
    return {"c_sub": e.substitutions, "c_del": e.deletions, "c_ins": e.insertions, "c_ref": e.reference_length}


def mps_bytes() -> int:
    return torch.mps.driver_allocated_memory() if torch.backends.mps.is_available() else 0


def synchronize(device: str) -> None:
    """Wait for queued GPU work, so per-clip timing measures the decode."""
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(ROOT / "data/mixat/manifest.jsonl"))
    ap.add_argument("--model", required=True, help="original, adapted, or a local checkpoint path")
    ap.add_argument("--dtype", choices=DTYPES, required=True)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "data/experiments/full-test")
    ap.add_argument("--limit", type=int, default=0, help="debug only: score the first N clips")
    ap.add_argument("--episodes", nargs="*", default=None,
                    help="restrict to these episodes (development subset); output is tagged 'dev'")
    args = ap.parse_args()

    name = args.model if args.model in MODELS else Path(args.model).name
    model_id = MODELS.get(args.model, args.model)
    tag = "-dev" if args.episodes else ""
    out = args.output_dir / f"{name}-{args.dtype}{tag}.jsonl"
    meta_path = out.with_suffix(".meta.json")
    rows = load_manifest(args.manifest, split="test")
    if args.episodes:
        rows = [r for r in rows if r.meeting in set(args.episodes)]
    if args.limit:
        rows = rows[: args.limit]
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [r for r in rows if r.id not in done]
    print(f"{name}/{args.dtype}: {len(done)} done, {len(todo)} to score", flush=True)
    if not todo:
        return

    device = torch_device()
    if device == "cpu" and args.dtype == "float16":
        raise SystemExit("float16 is only meaningful on a GPU (MPS or CUDA); production uses float32 on CPU")
    dtype = DTYPES[args.dtype]
    t0 = time.monotonic()
    # Repo IDs load from the HF cache directly: the cached openai/whisper-small snapshot
    # lacks non-PyTorch files, which makes local_model_path's snapshot lookup refuse it.
    path = local_model_path(model_id) if Path(model_id).is_dir() else model_id
    cohere = AutoConfig.from_pretrained(path, local_files_only=True).model_type == "cohere_asr"
    if cohere:
        from transformers import AutoProcessor, CohereAsrForConditionalGeneration

        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        model = CohereAsrForConditionalGeneration.from_pretrained(path, local_files_only=True,
                                                                  **dtype_kwarg(dtype))
        decoding = {"num_beams": 1, "do_sample": False, "max_new_tokens": 448, "language": "ar"}
    else:
        processor = WhisperProcessor.from_pretrained(path, local_files_only=True)
        model = WhisperForConditionalGeneration.from_pretrained(path, local_files_only=True, **dtype_kwarg(dtype))
        gc = model.generation_config
        gc.language, gc.task, gc.forced_decoder_ids = None, "transcribe", None
        decoding = {"num_beams": 1, "do_sample": False, "max_length": 448,
                    "task": "transcribe", "language": "auto-detect"}
    model.to(device).eval()
    load_seconds = time.monotonic() - t0

    def transcribe_cohere(audio) -> str:
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt", language="ar")
        inputs.to(device, dtype=dtype)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=448, num_beams=1, do_sample=False)
        text = processor.decode(ids, skip_special_tokens=True)
        return (text[0] if isinstance(text, list) else text).strip()

    def transcribe(audio) -> str:
        if cohere:
            return transcribe_cohere(audio)
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        with torch.inference_mode():
            ids = model.generate(
                input_features=inputs.input_features.to(device, dtype=dtype),
                attention_mask=inputs.attention_mask.to(device),
                max_length=448, num_beams=1, do_sample=False,
                # Token IDs only; returning the cache hits a Transformers MPS bug.
                return_dict_in_generate=False,
            )
        return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    transcribe(todo[0].load_audio())  # warm-up, untimed and unrecorded
    peak_mps = mps_bytes()
    out.parent.mkdir(parents=True, exist_ok=True)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with out.open("a", encoding="utf-8") as f:
        for n, row in enumerate(todo, 1):
            audio = row.load_audio()
            synchronize(device)
            start = time.monotonic()
            hypothesis = transcribe(audio)
            synchronize(device)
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

    # MPS figure is the driver allocation sampled after each clip, an upper bound
    # on model+activations, not an exact peak. CUDA's is the allocator's own peak.
    meta = {"model": model_id, "condition": name, "dtype": args.dtype, "device": device,
            "decoding": decoding,
            "load_seconds_last_session": load_seconds,
            "peak_mps_driver_bytes_last_session": peak_mps,
            "peak_cuda_allocated_bytes_last_session":
                torch.cuda.max_memory_allocated() if device == "cuda" else None,
            "peak_process_rss_bytes_last_session": peak_rss_bytes(),
            "torch": torch.__version__, "clips_in_manifest_test": len(rows)}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
