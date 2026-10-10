#!/usr/bin/env python3
"""Turn transcripts into an evaluation manifest.

Accepts the formats annotation work actually produces:

  .srt / .vtt   subtitle files with timings
  .tsv          start<TAB>end<TAB>speaker<TAB>variety<TAB>text
  .txt          one utterance per line, no timings (whole-file audio)

    python scripts/make_manifest.py --audio m1.wav --transcript m1.srt \
        --meeting mtg01 --split test --out data/eval/manifest.jsonl

Appends, so several meetings build one manifest. `variety` is left unset unless
the source provides it — see docs/EVALUATION.md for why annotating it matters.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_TS = re.compile(r"(\d{1,2}):(\d{2}):(\d{2})[.,](\d{1,3})")


def _seconds(stamp: str) -> float:
    m = _TS.search(stamp)
    if not m:
        raise ValueError(f"unparseable timestamp: {stamp!r}")
    h, mi, s, ms = m.groups()
    return int(h) * 3600 + int(mi) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def parse_subtitles(path: Path) -> list[dict]:
    """Parse .srt or .vtt. Speaker prefixes like "S1: text" are pulled out."""
    text = path.read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"^WEBVTT.*?\n\n", "", text, flags=re.S)

    out = []
    for block in re.split(r"\n\s*\n", text):
        lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
        if not lines:
            continue
        if lines[0].isdigit():
            lines = lines[1:]
        if not lines or "-->" not in lines[0]:
            continue
        start_s, end_s = lines[0].split("-->")[:2]
        body = " ".join(lines[1:]).strip()
        if not body:
            continue

        speaker = None
        m = re.match(r"^([A-Za-z0-9_ .-]{1,24}):\s*(.+)$", body)
        if m:
            speaker, body = m.group(1).strip(), m.group(2).strip()

        out.append({
            "start": round(_seconds(start_s), 3),
            "end": round(_seconds(end_s), 3),
            "speaker": speaker,
            "reference": body,
        })
    return out


def parse_tsv(path: Path) -> list[dict]:
    out = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 5:
            raise ValueError(
                f"{path}:{lineno}: expected 5 tab-separated fields "
                "(start, end, speaker, variety, text)"
            )
        start, end, speaker, variety, body = parts[:5]
        out.append({
            "start": float(start) if start.strip() else None,
            "end": float(end) if end.strip() else None,
            "speaker": speaker.strip() or None,
            "variety": variety.strip() or None,
            "reference": body.strip(),
        })
    return out


def parse_lines(path: Path) -> list[dict]:
    return [
        {"reference": ln.strip(), "start": None, "end": None, "speaker": None}
        for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--transcript", required=True)
    ap.add_argument("--meeting", default=None)
    ap.add_argument("--split", default="test", choices=["train", "test", "dev"])
    ap.add_argument("--variety", default=None,
                    help="apply to every utterance when the transcript has no column")
    ap.add_argument("--out", default="data/eval/manifest.jsonl")
    args = ap.parse_args()

    audio = Path(args.audio)
    transcript = Path(args.transcript)
    if not audio.exists():
        raise SystemExit(f"no audio at {audio}")
    if not transcript.exists():
        raise SystemExit(f"no transcript at {transcript}")

    suffix = transcript.suffix.lower()
    if suffix in (".srt", ".vtt"):
        rows = parse_subtitles(transcript)
    elif suffix == ".tsv":
        rows = parse_tsv(transcript)
    else:
        rows = parse_lines(transcript)
    if not rows:
        raise SystemExit(f"no utterances parsed from {transcript}")

    meeting = args.meeting or audio.stem
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with out.open("a", encoding="utf-8") as fh:
        for i, row in enumerate(rows):
            record = {
                "id": f"{meeting}_u{i:04d}",
                "meeting": meeting,
                "audio": str(audio),
                "reference": row["reference"],
                "split": args.split,
            }
            for key in ("start", "end", "speaker"):
                if row.get(key) is not None:
                    record[key] = row[key]
            variety = row.get("variety") or args.variety
            if variety:
                record["variety"] = variety
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    print(f"appended {written} utterances for meeting {meeting!r} → {out}")
    if not any(r.get("variety") for r in rows) and not args.variety:
        print("\n  note: no `variety` labels. Emirati and MSA share a script, so")
        print("  without them both collapse into 'msa' and the comparison the")
        print("  project is testing becomes invisible. See docs/EVALUATION.md.")


if __name__ == "__main__":
    main()
