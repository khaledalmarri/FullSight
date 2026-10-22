"""Build small English test manifests to check fine-tuning did not cost English.

Mixat is 62% Emirati, 35% code-switched and only 3% English, so its test sample
cannot show whether adapting Whisper on it degraded plain English. These sets
can. None of them is ever used for training or model selection.

  ami          real English meetings, headset mics (AMI IHM test)      CC BY 4.0
  edacc        accented conversational English (EdAcc test)           CC BY-SA 4.0
  librispeech  clean read audiobooks (LibriSpeech test-clean)          CC BY 4.0

The sample is spread over as many meetings / speakers as possible — a shard
holds only a few conversations, so taking one shard would test a couple of
voices. Metadata is read remotely from every shard of a pinned revision, groups
are chosen evenly (for EdAcc, one speaker per first language before any repeat),
then a few utterances of at least MIN_WORDS words are taken from each, and only
the parquet row groups holding them are downloaded. The selection is fixed
before any model is scored. Each set gets data/english/<name>/manifest.jsonl
with split "test", so scripts/benchmark_mixat.py scores it unchanged:

    python scripts/prepare_english_eval.py
    python scripts/benchmark_mixat.py --manifest data/english/ami/manifest.jsonl \\
        --model openai/whisper-large-v3 --limit 100 --output data/english/ami/large-v3.json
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
from scipy.signal import resample_poly

SETS = {
    "ami": {"repo": "edinburghcstr/ami", "revision": "46f28f2503e2ec48f8867a84eef356c70476beab",
            "glob": "ihm/test-*.parquet", "license": "CC-BY-4.0", "per_group": 7,
            "id": "audio_id", "group": "meeting_id", "speaker": "speaker_id"},
    "edacc": {"repo": "edinburghcstr/edacc", "revision": "d9ae7bd344f0562b766ec93ee5ce8f2f9568ce66",
              "glob": "data/test-*.parquet", "license": "CC-BY-SA-4.0", "per_group": 4,
              "id": None, "group": "speaker", "speaker": "speaker", "diverse_by": "l1",
              "extra": ["l1", "accent"]},
    "librispeech": {"repo": "openslr/librispeech_asr", "revision": "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1",
                    "glob": "clean/test/*.parquet", "license": "CC-BY-4.0", "per_group": 3,
                    "id": "id", "group": "speaker_id", "speaker": "speaker_id"},
}
MIN_WORDS = 4
"""AMI is full of one-word backchannels ("YEAH"); they say little about a model."""

_ANNOTATION = re.compile(r"<[^>]*>|\[[^\]]*\]|\([^)]*\)")


def clean(text: str) -> str:
    """Drop annotation tags (<laugh>, [noise]); scoring lowercases and strips punctuation."""
    return " ".join(_ANNOTATION.sub(" ", text).split())


def _evenly(items: list, n: int) -> list:
    if len(items) <= n:
        return list(items)
    return [items[int(i)] for i in np.linspace(0, len(items) - 1, n, dtype=int)]


def select(spec: dict, files: list[str], fs: HfFileSystem, per_set: int) -> list[dict]:
    """Choose (file, row group, offset) picks from metadata alone."""
    columns = [c for c in {"text", spec["group"], spec["speaker"], spec["id"], *spec.get("extra", [])} if c]
    by_group: dict[str, list[dict]] = defaultdict(list)
    for f in files:
        with fs.open(f) as fh:
            meta = pq.ParquetFile(fh).metadata
            table = pq.ParquetFile(fh).read(columns=columns)
        starts = np.cumsum([0] + [meta.row_group(i).num_rows for i in range(meta.num_row_groups)])
        for i, rec in enumerate(table.to_pylist()):
            if len(clean(rec["text"]).split()) >= MIN_WORDS:
                rg = int(np.searchsorted(starts, i, side="right") - 1)
                by_group[str(rec[spec["group"]])].append(
                    {**rec, "file": f, "row_group": rg, "offset": i - int(starts[rg])})

    groups = sorted(by_group)
    if key := spec.get("diverse_by"):
        # One group per distinct value (e.g. first language) before any repeat.
        seen, first, rest = set(), [], []
        for g in groups:
            (rest if by_group[g][0][key] in seen else first).append(g)
            seen.add(by_group[g][0][key])
        groups = first + rest
    n_groups = math.ceil(per_set / spec["per_group"])
    chosen = groups[:n_groups] if spec.get("diverse_by") else _evenly(groups, n_groups)

    picks = []
    for g in chosen:
        rows = by_group[g]
        # Stay within one row group per speaker/meeting to keep the download small.
        rg = max({(r["file"], r["row_group"]) for r in rows},
                 key=lambda k: sum((r["file"], r["row_group"]) == k for r in rows))
        picks += _evenly([r for r in rows if (r["file"], r["row_group"]) == rg], spec["per_group"])
    return picks[:per_set]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=Path("data/english"))
    ap.add_argument("--per-set", type=int, default=100)
    args = ap.parse_args()
    fs = HfFileSystem()

    for name, spec in SETS.items():
        root = f"datasets/{spec['repo']}@{spec['revision']}"
        files = sorted(fs.glob(f"{root}/{spec['glob']}"))
        picks = select(spec, files, fs, args.per_set)

        out_dir = args.output / name
        if out_dir.exists():
            shutil.rmtree(out_dir)
        (out_dir / "audio").mkdir(parents=True)
        rows, seconds = [], 0.0
        needed: dict[tuple[str, int], list[dict]] = defaultdict(list)
        for p in picks:
            needed[(p["file"], p["row_group"])].append(p)
        for (f, rg), group_picks in needed.items():
            with fs.open(f) as fh:
                audio_col = pq.ParquetFile(fh).read_row_group(rg, columns=["audio"]).column("audio")
            for p in group_picks:
                blob = audio_col[p["offset"]].as_py()
                audio, sr = sf.read(io.BytesIO(blob["bytes"]), dtype="float32", always_2d=True)
                audio = audio.mean(axis=1)
                if sr != 16000:
                    divisor = math.gcd(sr, 16000)
                    audio = resample_poly(audio, 16000 // divisor, sr // divisor).astype(np.float32)
                duration = len(audio) / 16000
                if not 0.2 <= duration <= 30:
                    continue  # Whisper's window; never truncate paired audio
                uid = str(p[spec["id"]]) if spec["id"] else f"{p[spec['speaker']]}-{p['row_group']}-{p['offset']}"
                path = out_dir / "audio" / f"{uid}.wav"
                sf.write(path, np.rint(np.clip(audio, -1, 1) * 32767).astype(np.int16), 16000, subtype="PCM_16")
                rows.append({"id": uid, "meeting": str(p[spec["group"]]), "speaker": str(p[spec["speaker"]]),
                             "audio": str(path.resolve()), "reference": clean(p["text"]),
                             "split": "test", "variety": "english", "duration": duration,
                             **{k: p[k] for k in spec.get("extra", [])}})
                seconds += duration
        rows.sort(key=lambda r: (r["meeting"], r["id"]))
        (out_dir / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        (out_dir / "provenance.json").write_text(json.dumps({
            "dataset": spec["repo"], "revision": spec["revision"], "files": spec["glob"],
            "license": spec["license"], "utterances": len(rows), "seconds": seconds,
            "groups": len({r["meeting"] for r in rows}), "speakers": len({r["speaker"] for r in rows}),
            "selection": f"groups chosen evenly, {spec['per_group']} utterances of >= {MIN_WORDS} words "
                         "each; fixed before scoring",
            "use": "English regression check only; never trained on or used for selection",
        }, indent=2))
        print(f"{name}: {len(rows)} utterances, {seconds / 60:.1f} min, "
              f"{len({r['meeting'] for r in rows})} groups, {len({r['speaker'] for r in rows})} speakers",
              flush=True)


if __name__ == "__main__":
    main()
