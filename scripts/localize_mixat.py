"""Recreate the Mixat audio on another machine and verify it is identical.

data/mixat/manifest.jsonl records absolute audio paths from the machine that ran
scripts/prepare_mixat.py, plus each clip's PCM SHA-256. This downloads only the
requested splits' shards (default: test) at the same revision, decodes them exactly as prepare_mixat.py does,
writes every clip whose hash matches, and writes a machine-local manifest. The
source audio is 44.1 kHz, and resampling to 16 kHz can round a few samples
differently on another platform's scipy, so a clip whose hash differs is still
accepted when its source filename and sample count match; the count of such
clips is reported and recorded in the manifest (`pcm_exact`).

    python scripts/localize_mixat.py                     # test only, for benchmarks
    python scripts/localize_mixat.py --splits test,train # also training audio
    python scripts/benchmark_asr_full.py --manifest data/mixat/audio/manifest.jsonl ...

The local manifest sits inside the git-ignored audio folder, so the tracked
manifest is never rewritten. Any missing or mismatched clip is a hard error.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import snapshot_download
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
REPO = "sqrk/mixat-tri"
REVISION = "ea2f4bbb3f2cc52bfbc7dfcc50cf1a27394f2eed"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/mixat/manifest.jsonl")
    ap.add_argument("--audio-dir", type=Path, default=ROOT / "data/mixat/audio")
    ap.add_argument("--splits", default="test", help="comma-separated official splits")
    args = ap.parse_args()
    splits = args.splits.split(",")

    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    wanted = {r["pcm_sha256"]: r for r in rows if r["split"] in splits}
    by_source = {(r["split"], r["source_filename"]): r for r in wanted.values()}
    cache = Path(snapshot_download(REPO, repo_type="dataset", revision=REVISION,
                                   allow_patterns=[f"data/{s}-*.parquet" for s in splits], max_workers=4))
    found = {}
    shards = [(s, shard) for s in splits for shard in sorted((cache / "data").glob(f"{s}-*.parquet"))]
    for split, shard in shards:
        print(f"Decoding {shard.name}", flush=True)
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=8):
            for rec in batch.to_pylist():
                # Same decode as prepare_mixat.py: mono mean, resample to 16 kHz, int16.
                audio, sr = sf.read(io.BytesIO(rec["audio"]["bytes"]), dtype="float32", always_2d=True)
                audio = audio.mean(axis=1)
                if sr != 16000:
                    divisor = math.gcd(sr, 16000)
                    audio = resample_poly(audio, 16000 // divisor, sr // divisor).astype(np.float32)
                pcm = np.rint(np.clip(audio, -1, 1) * 32767).astype(np.int16)
                row = wanted.get(hashlib.sha256(pcm.tobytes()).hexdigest())
                exact = row is not None
                if row is None:
                    row = by_source.get((split, rec["audio"]["path"]))
                    # duration is the 44.1 kHz source length; resampling rounds the 16 kHz length up
                    if row is None or abs(row["duration"] * 16000 - len(pcm)) > 1:
                        continue  # excluded clip, as in the original preparation
                if row["pcm_sha256"] in found:
                    continue  # duplicate clip
                path = args.audio_dir / row["split"] / (row["id"] + ".wav")
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    sf.write(path, pcm, 16000, subtype="PCM_16")
                found[row["pcm_sha256"]] = {**row, "audio": str(path.resolve()), "pcm_exact": exact}

    missing = [r["id"] for h, r in wanted.items() if h not in found]
    if missing:
        raise SystemExit(f"{len(missing)} clips did not match the manifest hashes, e.g. {missing[:5]}")
    local = [found[r["pcm_sha256"]] for r in rows if r["split"] in splits]
    out = args.audio_dir / "manifest.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in local), encoding="utf-8")
    inexact = sum(not r["pcm_exact"] for r in local)
    print(f"{len(local)} {'+'.join(splits)} clips: {len(local) - inexact} identical PCM, {inexact} same clip and length with "
          f"resampling rounding differences; local manifest: {out}", flush=True)


if __name__ == "__main__":
    main()
