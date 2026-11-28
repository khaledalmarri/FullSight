"""Download the publisher-linked Mixat release and preserve its official splits.

No utterance-random validation split: speakers are not annotated. All test data
stays held out. Square brackets mark English spans; remove only those delimiters.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import snapshot_download
from scipy.signal import resample_poly

REPO = "sqrk/mixat-tri"
REVISION = "ea2f4bbb3f2cc52bfbc7dfcc50cf1a27394f2eed"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("data/mixat"))
    ap.add_argument("--first-shard-only", action="store_true", help="feasibility data only")
    args = ap.parse_args()
    patterns = ["README.md", "data/*.parquet"]
    if args.first_shard_only:
        patterns = ["README.md", "data/train-00000*.parquet", "data/test-00000*.parquet"]
    cache = Path(snapshot_download(REPO, repo_type="dataset", revision=REVISION,
                                   allow_patterns=patterns, max_workers=3))
    args.output.mkdir(parents=True, exist_ok=True)
    rows, excluded, hashes = [], [], {}
    counts = Counter()
    durations = Counter()
    for split in ("train", "test"):
        shards = sorted((cache / "data").glob(f"{split}-*.parquet"))
        if args.first_shard_only:
            shards = shards[:1]
        for shard in shards:
            print(f"Preparing {shard.name}", flush=True)
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=8):
                for rec in batch.to_pylist():
                    source = rec["audio"]["path"]
                    name = Path(source).stem
                    audio, sr = sf.read(io.BytesIO(rec["audio"]["bytes"]), dtype="float32", always_2d=True)
                    duration = len(audio) / sr
                    text = " ".join(rec["transcript"].replace("[", "").replace("]", "").split())
                    if not text or not .2 <= duration <= 30:
                        excluded.append({"source": source, "split": split, "seconds": duration,
                                         "reason": "empty target or outside 0.2–30 s; never truncate paired audio"})
                        continue
                    audio = audio.mean(axis=1)
                    if sr != 16000:
                        divisor = math.gcd(sr, 16000)
                        audio = resample_poly(audio, 16000 // divisor, sr // divisor).astype(np.float32)
                    pcm = np.rint(np.clip(audio, -1, 1) * 32767).astype(np.int16)
                    digest = hashlib.sha256(pcm.tobytes()).hexdigest()
                    if digest in hashes:
                        if hashes[digest] != split:
                            raise ValueError(f"Audio duplicated across splits: {source}")
                        excluded.append({"source": source, "split": split, "reason": "duplicate PCM"})
                        continue
                    hashes[digest] = split
                    path = args.output / "audio" / split / (name + ".wav")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if not path.exists():
                        sf.write(path, pcm, 16000, subtype="PCM_16")
                    # Filename identifies the original podcast and episode. Never invent speaker IDs.
                    episode = "_".join(name.split("_")[:2])
                    rows.append({"id": name, "meeting": episode, "speaker": None,
                                 "audio": str(path.resolve()), "reference": text, "split": split,
                                 "variety": {"CS": "code_switched", "English": "english",
                                             "Arabic": "emirati"}.get(rec["language"]),
                                 "source_filename": source, "duration": duration, "pcm_sha256": digest})
                    counts[split] += 1
                    durations[split] += duration
    (args.output / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                                encoding="utf-8")
    provenance = {"dataset": REPO, "revision": REVISION, "license": "CC-BY-NC-SA-4.0",
                  "publisher": "https://github.com/mbzuai-nlp/mixat",
                  "updated_release_link": "https://github.com/mbzuai-nlp/PolyWER",
                  "counts": dict(counts), "seconds": dict(durations), "excluded": excluded,
                  "feasibility_subset": args.first_shard_only,
                  "targets": "transcript; square bracket delimiters removed, whitespace collapsed; no translation",
                  "split_policy": "official train/test; no dev; fixed training budget",
                  "limitation": "No utterance speaker IDs; speaker-disjointness cannot be independently audited."}
    (args.output / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    print(json.dumps({"counts": dict(counts), "seconds": dict(durations), "excluded": len(excluded)}), flush=True)


if __name__ == "__main__":
    main()
