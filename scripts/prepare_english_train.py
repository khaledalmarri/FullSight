"""Build an English *training* manifest so Emirati adaptation keeps English.

Mixat is 3% English, and data/experiments/english-regression showed adapting on
it alone moves English WER (EdAcc got worse for Small). Mixing a few hours of
English meeting speech into training (train_whisper --extra-manifest) is the
standard guard, and is what lets one model serve Arabic, English and mixed
meetings.

Source: AMI IHM *train* split (real English meetings, headset mics, CC BY 4.0).
Its meetings are disjoint from the AMI *test* meetings used by
prepare_english_eval.py, so the English regression check stays held out.

AMI transcripts are upper case without punctuation. Whisper would learn to
caption English that way, so text is lower-cased, sentence-initial letters and
"I" are capitalised, and a final full stop is added. Scoring normalises case
and punctuation anyway; this only keeps captions readable.

    python scripts/prepare_english_train.py --hours 3
    python -m full_sight.finetune.train_whisper ... --extra-manifest data/english-train/manifest.jsonl
"""
from __future__ import annotations

import argparse
import io
import json
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfFileSystem
from prepare_english_eval import MIN_WORDS, clean
from scipy.signal import resample_poly

REPO, REVISION = "edinburghcstr/ami", "46f28f2503e2ec48f8867a84eef356c70476beab"
GLOB = "ihm/train-*.parquet"


def readable(text: str) -> str:
    text = clean(text).lower()
    text = re.sub(r"\bi\b", "I", text)
    text = re.sub(r"\bi'(m|ll|ve|d)\b", lambda m: "I'" + m.group(1), text)
    return (text[:1].upper() + text[1:] + ".") if text else text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=Path("data/english-train"))
    ap.add_argument("--hours", type=float, default=3.0,
                    help="English audio to take; ~25-35%% of the Arabic training hours is a common mix")
    ap.add_argument("--min-seconds", type=float, default=2.0,
                    help="skip backchannels; short clips also teach Whisper to stop early")
    args = ap.parse_args()

    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{REPO}@{REVISION}/{GLOB}"))
    budget = args.hours * 3600
    per_file = budget / len(files)

    out_dir = args.output
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "audio").mkdir(parents=True)
    rows, seconds = [], 0.0
    for n, f in enumerate(files, 1):
        with fs.open(f) as fh:
            pf = pq.ParquetFile(fh)
            meta = pf.metadata
            table = pf.read(columns=["audio_id", "meeting_id", "speaker_id", "text", "begin_time", "end_time"])
        starts = np.cumsum([0] + [meta.row_group(i).num_rows for i in range(meta.num_row_groups)])
        candidates = [
            {**r, "row_group": int(np.searchsorted(starts, i, side="right") - 1), "index": i}
            for i, r in enumerate(table.to_pylist())
            if len(clean(r["text"]).split()) >= MIN_WORDS
            and args.min_seconds <= r["end_time"] - r["begin_time"] <= 30
        ]
        # Spread over the shard's meetings and speakers rather than its first minutes.
        step = max(1, len(candidates) // max(1, int(per_file / 6)))
        picks, taken = [], 0.0
        for r in candidates[::step]:
            if taken >= per_file:
                break
            picks.append(r)
            taken += r["end_time"] - r["begin_time"]

        by_group: dict[int, list[dict]] = defaultdict(list)
        for p in picks:
            by_group[p["row_group"]].append(p)
        for rg, group_picks in by_group.items():
            with fs.open(f) as fh:
                audio_col = pq.ParquetFile(fh).read_row_group(rg, columns=["audio"]).column("audio")
            for p in group_picks:
                blob = audio_col[p["index"] - int(starts[rg])].as_py()
                audio, sr = sf.read(io.BytesIO(blob["bytes"]), dtype="float32", always_2d=True)
                audio = audio.mean(axis=1)
                if sr != 16000:
                    divisor = math.gcd(sr, 16000)
                    audio = resample_poly(audio, 16000 // divisor, sr // divisor).astype(np.float32)
                duration = len(audio) / 16000
                if not 0.2 <= duration <= 30:
                    continue  # Whisper's window; never truncate paired audio
                path = out_dir / "audio" / f"{p['audio_id']}.wav"
                sf.write(path, np.rint(np.clip(audio, -1, 1) * 32767).astype(np.int16), 16000, subtype="PCM_16")
                rows.append({"id": p["audio_id"], "meeting": p["meeting_id"], "speaker": p["speaker_id"],
                             "audio": str(path.resolve()), "reference": readable(p["text"]),
                             "split": "train", "variety": "english", "duration": duration})
                seconds += duration
        print(f"{n}/{len(files)} shards, {seconds / 3600:.2f} h", flush=True)

    rows.sort(key=lambda r: (r["meeting"], r["id"]))
    (out_dir / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (out_dir / "provenance.json").write_text(json.dumps({
        "dataset": REPO, "revision": REVISION, "files": GLOB, "license": "CC-BY-4.0",
        "utterances": len(rows), "seconds": seconds,
        "meetings": len({r["meeting"] for r in rows}), "speakers": len({r["speaker"] for r in rows}),
        "text": "AMI upper case lower-cased; sentence start and 'I' capitalised; final full stop added",
        "use": "training only (train_whisper --extra-manifest); AMI test meetings stay held out",
    }, indent=2), encoding="utf-8")
    print(f"{len(rows)} clips, {seconds / 3600:.2f} h, {len({r['meeting'] for r in rows})} meetings")


if __name__ == "__main__":
    main()
