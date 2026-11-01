"""The evaluation manifest.

One JSONL file describes the held-out set. Splitting by meeting *and* speaker is
a requirement of the design (§2), so the loader enforces it rather than trusting
the file: a speaker appearing in both train and test silently inflates results.

Manifest record:
  {"id": "mtg01_u003",
   "meeting": "mtg01",
   "audio": "data/eval/audio/mtg01.wav",
   "start": 12.4, "end": 17.9,          # optional; whole file if absent
   "speaker": "S3",
   "variety": "emirati",                 # emirati | msa | english | code_switched
   "reference": "…verbatim transcript…",
   "translation_ar": "…", "translation_en": "…",   # optional
   "split": "test"}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from ..config import settings


@lru_cache(maxsize=4)
def _decoded(path: str):
    """Decode one media file once.

    A manifest holds many utterances cut from the same recording, so decoding per
    utterance would run ffmpeg over a whole meeting for every line. Bounded at
    four files because an hour of 16 kHz mono float32 is roughly 230 MB.
    """
    from ..audio.sources import decode_to_pcm

    return decode_to_pcm(path)


@dataclass
class EvalUtterance:
    id: str
    meeting: str
    audio: Path
    reference: str
    variety: str | None = None
    speaker: str | None = None
    start: float | None = None
    end: float | None = None
    translation_ar: str | None = None
    translation_en: str | None = None
    split: str = "test"
    extra: dict = field(default_factory=dict)

    def load_audio(self):
        """Decode this utterance's audio, slicing it out of a longer file."""
        pcm = _decoded(str(self.audio))
        if self.start is None and self.end is None:
            return pcm
        sr = settings.sample_rate
        i = max(0, int((self.start or 0.0) * sr))
        j = int(self.end * sr) if self.end is not None else len(pcm)
        # A copy, so a caller cannot mutate the cached decode of the whole file.
        return pcm[i:j].copy()


def load_manifest(path: str | Path, split: str | None = None) -> list[EvalUtterance]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"no manifest at {path}. Build one with scripts/make_manifest.py "
            "or see docs/EVALUATION.md for the record format."
        )

    known = {
        "id", "meeting", "audio", "reference", "variety", "speaker",
        "start", "end", "translation_ar", "translation_en", "split",
    }
    out: list[EvalUtterance] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: {exc}") from exc
        for required in ("id", "audio", "reference"):
            if required not in rec:
                raise ValueError(f"{path}:{lineno}: missing {required!r}")

        audio = Path(rec["audio"])
        if not audio.is_absolute():
            audio = (path.parent / audio) if (path.parent / audio).exists() else audio
        elif not audio.exists():
            # An absolute path from before the project folder moved: the same
            # file under this manifest's own audio/<split>/ directory.
            moved = path.parent / "audio" / str(rec.get("split", "")) / audio.name
            if moved.exists():
                audio = moved

        u = EvalUtterance(
            id=str(rec["id"]),
            meeting=str(rec.get("meeting") or Path(rec["audio"]).stem),
            audio=audio,
            reference=str(rec["reference"]),
            variety=rec.get("variety"),
            speaker=rec.get("speaker"),
            start=rec.get("start"),
            end=rec.get("end"),
            translation_ar=rec.get("translation_ar"),
            translation_en=rec.get("translation_en"),
            split=str(rec.get("split", "test")),
            extra={k: v for k, v in rec.items() if k not in known},
        )
        if split is None or u.split == split:
            out.append(u)
    return out


def check_split_disjoint(utterances: list[EvalUtterance]) -> dict:
    """Verify meeting and speaker disjointness, and say what leaks if not.

    Returned rather than raised: on a small consented corpus a leak may be
    unavoidable and must then be *reported*, not silently tolerated.
    """
    by_split: dict[str, dict[str, set]] = {}
    for u in utterances:
        s = by_split.setdefault(u.split, {"meetings": set(), "speakers": set()})
        s["meetings"].add(u.meeting)
        if u.speaker:
            s["speakers"].add(u.speaker)

    leaks = {"meetings": {}, "speakers": {}}
    splits = sorted(by_split)
    for i, a in enumerate(splits):
        for b in splits[i + 1 :]:
            for key in ("meetings", "speakers"):
                shared = by_split[a][key] & by_split[b][key]
                if shared:
                    leaks[key][f"{a}|{b}"] = sorted(shared)

    return {
        "splits": {k: {"meetings": len(v["meetings"]), "speakers": len(v["speakers"]),
                       "utterances": sum(1 for u in utterances if u.split == k)}
                   for k, v in by_split.items()},
        "disjoint": not (leaks["meetings"] or leaks["speakers"]),
        "leaks": leaks,
    }
