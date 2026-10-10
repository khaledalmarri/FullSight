"""Training data for Emirati adaptation.

Two sources, one format:

  * a Hugging Face dataset (Mixat Emirati-English speech), subject to its
    research terms — the proposal is explicit that use is conditional on them, so
    the id is configuration, not a hardcoded download;
  * a local JSONL manifest of consented or scripted recordings, the same format
    the evaluation set uses.

Both yield {"audio": float32 @16k, "text": str}. Splitting is by meeting and
speaker (§2); `build_splits` does that grouping rather than shuffling rows, since
a random split over utterances would put the same speaker on both sides.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import settings
from ..eval.dataset import load_manifest

log = logging.getLogger(__name__)

MIXAT_DEFAULT = "sqrk/mixat-tri"
"""Updated release linked by the official Mixat/PolyWER repositories.
Use scripts/prepare_mixat.py to preserve official train/test splits: this release
has no per-utterance speaker IDs for automatic development splitting.
"""


@dataclass
class Example:
    audio: np.ndarray
    text: str
    speaker: str | None = None
    group: str | None = None
    """The unit splits are taken over: a meeting, a session, or a recording."""
    span_ms: tuple[int, int] | None = None
    """Start/end within the source recording, when the clip id records it (Mixat)."""


def _span_from_id(clip_id: str) -> tuple[int, int] | None:
    """Mixat ids end in `_<start ms>_<end ms>`; other manifests carry no span."""
    parts = clip_id.rsplit("_", 2)
    if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
        return int(parts[1]), int(parts[2])
    return None


def drop_partial_transcripts(examples: list[Example], min_words_per_second: float) -> list[Example]:
    """Drop clips whose transcript covers only part of the audio.

    About 11% of Mixat's training clips carry far fewer words than their audio
    holds (one word over 16 s, say), while every test clip runs at >= 1 word/s.
    Trained on them, Whisper learns to stop transcribing early.
    """
    kept = [e for e in examples
            if len(e.text.split()) >= min_words_per_second * len(e.audio) / settings.sample_rate]
    log.info("dropped %d of %d clips under %.2f words/s", len(examples) - len(kept), len(examples),
             min_words_per_second)
    return kept


def join_adjacent(examples: list[Example], max_seconds: float) -> list[Example]:
    """Merge back-to-back clips of one recording into clips of up to `max_seconds`.

    Mixat's training segments are much shorter than its test segments (10th
    percentile 0.8 s against 9.6 s), and adapted Large-v3 learned to end
    transcripts at the first pause. Only clips that abut exactly (one ends where
    the next starts) are joined, so audio and text stay aligned. Run this on the
    training side after the held-out split, never before it.
    """
    out: list[Example] = []
    for ex in examples:
        prev = out[-1] if out else None
        if (prev is not None and prev.span_ms and ex.span_ms and prev.group == ex.group
                and prev.span_ms[1] == ex.span_ms[0]
                and (len(prev.audio) + len(ex.audio)) <= max_seconds * settings.sample_rate):
            out[-1] = Example(audio=np.concatenate([prev.audio, ex.audio]),
                              text=f"{prev.text} {ex.text}", speaker=prev.speaker,
                              group=prev.group, span_ms=(prev.span_ms[0], ex.span_ms[1]))
        else:
            out.append(ex)
    log.info("joined adjacent clips up to %.0f s: %d -> %d examples", max_seconds, len(examples), len(out))
    return out


def from_manifest(
    path: str | Path,
    split: str | None = None,
    group_by: str = "meeting",
) -> list[Example]:
    """Load a local manifest.

    `group_by` chooses the unit the held-out split is taken over. "meeting" is the
    stronger guarantee and the default; "speaker" is the fallback when the corpus
    is a single long meeting, and then disjointness holds by voice only — which
    has to be stated in the report, not assumed away.
    """
    if group_by not in ("meeting", "speaker"):
        raise ValueError(f"group_by must be 'meeting' or 'speaker', not {group_by!r}")

    out: list[Example] = []
    for u in load_manifest(path, split=split):
        try:
            audio = u.load_audio()
        except Exception:
            log.warning("skipping %s: audio unreadable", u.id)
            continue
        if audio.size < settings.sample_rate * 0.2:
            continue
        group = u.speaker if group_by == "speaker" else u.meeting
        out.append(Example(audio=audio, text=u.reference,
                           speaker=u.speaker, group=group, span_ms=_span_from_id(u.id)))
    return out


def from_hf(
    dataset_id: str | None = None,
    split: str = "train",
    text_column: str | None = None,
    limit: int | None = None,
) -> list[Example]:
    """Load a speech dataset from the Hub and normalise it to Examples.

    Column names differ between releases, so the transcript column is detected
    from a list of plausible names rather than assumed.
    """
    from datasets import Audio, load_dataset

    dataset_id = dataset_id or MIXAT_DEFAULT
    log.info("loading %s [%s]", dataset_id, split)
    ds = load_dataset(dataset_id, split=split, token=settings.hf_token)
    ds = ds.cast_column("audio", Audio(sampling_rate=settings.sample_rate))

    candidates = [text_column] if text_column else [
        "transcript", "transcription", "text", "sentence",
        "arabic", "ar", "normalized_text",
    ]
    column = next((c for c in candidates if c and c in ds.column_names), None)
    if column is None:
        raise ValueError(
            f"no transcript column in {dataset_id}; columns are {ds.column_names}. "
            "Pass --text-column."
        )
    speaker_col = next(
        (c for c in ("speaker", "speaker_id", "client_id") if c in ds.column_names), None
    )

    if speaker_col is None:
        raise ValueError(
            "Dataset has no speaker metadata. Prepare a reviewed local manifest with "
            "speaker/source groups and official splits; row-level random splitting is unsafe."
        )
    out: list[Example] = []
    for i, row in enumerate(ds):
        if limit and i >= limit:
            break
        text = (row.get(column) or "").strip()
        if not text:
            continue
        audio = np.asarray(row["audio"]["array"], dtype=np.float32)
        if audio.size < settings.sample_rate * 0.2:
            continue
        speaker = str(row[speaker_col]) if speaker_col else None
        out.append(Example(audio=audio, text=text, speaker=speaker,
                           group=speaker))
    log.info("loaded %d examples (transcript column: %s)", len(out), column)
    return out


def build_splits(
    examples: list[Example],
    eval_fraction: float = 0.1,
    seed: int = 13,
) -> tuple[list[Example], list[Example]]:
    """Group-disjoint train/eval split.

    Groups (meeting, else speaker) are assigned whole to one side, so no speaker
    is seen in training and scored in evaluation. With only one group present the
    split is refused rather than faked.
    """
    if not examples:
        raise ValueError("no training examples")
    if not 0 < eval_fraction < 1:
        raise ValueError("eval_fraction must lie between 0 and 1")
    # Connected groups keep speakers appearing in several meetings on one side.
    parents = list(range(len(examples)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    seen: dict[tuple[str, str], int] = {}
    for i, ex in enumerate(examples):
        if not ex.group and not ex.speaker:
            raise ValueError("speaker or source group metadata is required")
        for kind, value in (("group", ex.group), ("speaker", ex.speaker)):
            if value:
                key = (kind, value)
                if key in seen:
                    parents[root(i)] = root(seen[key])
                seen[key] = i
    groups: dict[str, list[Example]] = {}
    for i, ex in enumerate(examples):
        groups.setdefault(str(root(i)), []).append(ex)

    keys = sorted(groups)
    if len(keys) < 2:
        raise ValueError(
            f"a held-out split needs at least two groups; found one ({keys[0]!r}). "
            "With a single meeting, split by voice instead: pass "
            "--group-by speaker (disjointness then holds by speaker only, which "
            "belongs in the report). Otherwise add more meetings."
        )

    rng = random.Random(seed)
    rng.shuffle(keys)
    target = max(1, int(round(eval_fraction * len(examples))))

    held, taken = [], 0
    for k in keys[:-1]:
        if taken >= target and held:
            break
        held.append(k)
        taken += len(groups[k])

    held_set = set(held)
    train = [e for k in keys if k not in held_set for e in groups[k]]
    evalset = [e for k in held for e in groups[k]]
    log.info(
        "split: %d train / %d eval utterances; %d/%d groups; held-out groups: %s",
        len(train), len(evalset), len(keys) - len(held_set), len(held_set),
        ", ".join(sorted(held_set)[:8]),
    )
    return train, evalset
