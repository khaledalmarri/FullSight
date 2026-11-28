"""Score every candidate ASR model on your own recorded sentences.

Put the recordings in one folder, numbered in reading order (01.wav, 02.m4a, ...),
next to script.txt holding exactly what you said, one sentence per line in the
same order. Then:

    python scripts/voice_test.py data/voice-test

Each model is scored with scripts/benchmark_mixat.py (same greedy decoding as the
Mixat benchmarks), and a WER/CER table plus per-sentence hypotheses is printed.
A model whose results already exist is not re-run; pass --rerun to force it.
Models that are not on this machine are skipped; pass --download to fetch the
Hugging Face ones first.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import try_to_load_from_cache

ROOT = Path(__file__).resolve().parent.parent
AUDIO = {".wav", ".m4a", ".mp3", ".flac", ".ogg", ".webm"}
MODELS = {
    "small-mixat": str(ROOT / "models/whisper-small-mixat"),
    "turbo": "openai/whisper-large-v3-turbo",
    "turbo-clean": str(ROOT / "models/whisper-large-v3-turbo-mixat-decoder-joined-clean"),
    "large-v3": "openai/whisper-large-v3",
    "large-v3-decoder": str(ROOT / "models/whisper-large-v3-mixat-decoder"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--download", action="store_true", help="fetch missing Hugging Face models")
    args = ap.parse_args()

    folder = args.folder.resolve()
    clips = sorted(p for p in folder.iterdir() if p.suffix.lower() in AUDIO)
    lines = [s.strip() for s in (folder / "script.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    if len(clips) != len(lines):
        raise SystemExit(f"{len(clips)} recordings but {len(lines)} sentences in script.txt; they must match")

    manifest = folder / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as f:
        for clip, text in zip(clips, lines, strict=True):
            f.write(json.dumps({"id": clip.stem, "meeting": "voice-test", "audio": str(clip),
                                "reference": text, "split": "test"}, ensure_ascii=False) + "\n")

    env = dict(os.environ, TOKENIZERS_PARALLELISM="false")
    if not args.download:
        env["HF_HUB_OFFLINE"] = "1"
    results = {}
    for name in args.models.split(","):
        model = MODELS[name]
        if Path(model).is_absolute():
            if not Path(model).is_dir():
                print(f"skip {name}: {model} not found")
                continue
        elif not args.download and not isinstance(try_to_load_from_cache(model, "config.json"), str):
            print(f"skip {name}: {model} not downloaded (pass --download)")
            continue
        out = folder / "results" / f"{name}.json"
        if args.rerun or not out.exists():
            print(f"scoring {name} ...", flush=True)
            subprocess.run([sys.executable, str(ROOT / "scripts/benchmark_mixat.py"), "--manifest", str(manifest),
                            "--model", model, "--output", str(out), "--limit", str(len(clips))],
                           cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL)
        results[name] = json.loads(out.read_text())

    print(f"\n{len(clips)} sentences\n")
    print(f"{'model':<18}{'WER':>8}{'mean CER':>10}{'cut short':>11}{'seconds':>9}")
    for name, r in sorted(results.items(), key=lambda kv: kv[1]["wer"]["wer"]):
        print(f"{name:<18}{r['wer']['wer']:>8.1%}{r['mean_utterance_cer']:>10.1%}"
              f"{r['truncated_rate']:>11.0%}{r['seconds']:>9.0f}")

    print()
    for i, clip in enumerate(clips):
        print(f"[{clip.stem}] REF  {lines[i]}")
        for name, r in results.items():
            rec = r["records"][i]
            print(f"  {name:<16} {rec['wer']:>5.0%}  {rec['hypothesis'].strip()}")
        print()


if __name__ == "__main__":
    main()
