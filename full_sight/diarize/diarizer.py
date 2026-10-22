"""Speaker diarization and the account-mapping rule.

pyannote gives anonymous, provisional labels (SPEAKER_00, …). The proposal is
explicit that these may later be mapped to accounts but that "an account alone
is not treated as proof of voice identity" (§2), so that boundary is enforced in
code: `SpeakerRegistry` stores a mapping only when a human asserts it, and
records that it is an assertion, not a measurement.

Diarization runs on the complete recording after the meeting rather than live.
Community-1 needs the whole signal to cluster speakers consistently, and
relabelling captions mid-meeting would be worse than leaving them unlabelled.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import settings
from ..types import SpeakerTurn, TranscriptSegment

log = logging.getLogger(__name__)


def _cached_hf_token() -> str | None:
    """The token from `huggingface-cli login`, if there is one.

    Community-1 is gated, so it needs a token — but anyone who has already logged
    in should not have to set FULL_SIGHT_HF_TOKEN as well.
    """
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


class Diarizer:
    """Wrapper over pyannote's pipeline. Optional: absence degrades, not breaks."""

    def __init__(self, model: str | None = None, token: str | None = None) -> None:
        self.model = model or settings.diarize_model
        self.token = token or settings.hf_token or _cached_hf_token()
        self._pipeline = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        try:
            import pyannote.audio  # noqa: F401

            return True
        except Exception:
            return False

    def load(self) -> None:
        with self._lock:
            if self._pipeline is not None:
                return
            try:
                import torch
                from pyannote.audio import Pipeline
            except ImportError as exc:
                raise RuntimeError(
                    "diarization needs pyannote.audio: "
                    "pip install -r requirements-optional.txt"
                ) from exc

            log.info("loading diarization pipeline: %s", self.model)
            # pyannote 4 renamed use_auth_token to token; support both so the
            # project is not pinned to one line of releases.
            import inspect

            kw = (
                {"token": self.token}
                if "token" in inspect.signature(Pipeline.from_pretrained).parameters
                else {"use_auth_token": self.token}
            )
            try:
                pipeline = Pipeline.from_pretrained(self.model, **kw)
            except Exception as exc:
                raise RuntimeError(self._access_hint(exc)) from exc
            if pipeline is None:
                # from_pretrained returns None rather than raising when the
                # checkpoint cannot be read at all.
                raise RuntimeError(self._access_hint(None))
            if torch.cuda.is_available():
                # pyannote is fully supported on CUDA and much faster there.
                with contextlib.suppress(Exception):
                    pipeline.to(torch.device("cuda"))
            elif torch.backends.mps.is_available():
                # Some pyannote ops have no MPS kernel and fall back loudly;
                # CPU is reliable and fast enough for post-meeting processing.
                with contextlib.suppress(Exception):
                    pipeline.to(torch.device("cpu"))
            self._pipeline = pipeline

    def _access_hint(self, exc: Exception | None) -> str:
        """Turn a 403 into instructions, since that is the usual cause."""
        detail = f" ({type(exc).__name__}: {str(exc)[:160]})" if exc else ""
        gated = exc is not None and any(
            k in str(exc).lower() for k in ("gated", "403", "restricted", "unauthorized")
        )
        if gated or exc is None:
            return (
                f"cannot load {self.model!r}: access has not been granted.{detail}\n"
                f"  1. open https://huggingface.co/{self.model} and accept the terms\n"
                "  2. log in locally: huggingface-cli login (or set FULL_SIGHT_HF_TOKEN)\n"
                "Until then the meeting runs without speaker labels."
            )
        return f"cannot load {self.model!r}{detail}"

    def unload(self) -> None:
        with self._lock:
            self._pipeline = None

    def diarize(
        self,
        audio: np.ndarray | str | Path,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> list[SpeakerTurn]:
        """Return speaker turns.

        Failures are logged and yield an empty list rather than propagating:
        diarization is optional, and unlabelled captions are a better outcome than
        a lost transcript. A gated or missing checkpoint is the common case.
        """
        try:
            self.load()
        except Exception as exc:
            log.warning("diarization unavailable: %s", exc)
            return []

        import torch

        if isinstance(audio, (str, Path)):
            from ..audio.sources import decode_to_pcm

            wav = decode_to_pcm(audio)
        else:
            wav = np.asarray(audio, dtype=np.float32)

        if wav.size < settings.sample_rate:
            return []

        payload = {
            "waveform": torch.from_numpy(wav).unsqueeze(0),
            "sample_rate": settings.sample_rate,
        }
        kwargs = {
            k: v for k, v in (
                ("num_speakers", num_speakers),
                ("min_speakers", min_speakers),
                ("max_speakers", max_speakers),
            ) if v is not None
        }
        try:
            annotation = self._pipeline(payload, **kwargs)
        except Exception:
            log.exception("diarization failed")
            return []

        turns = [
            SpeakerTurn(start=float(seg.start), end=float(seg.end), speaker=str(label))
            for seg, _, label in annotation.itertracks(yield_label=True)
        ]
        turns.sort(key=lambda t: t.start)
        return turns


# --------------------------------------------------------------------------- #

def assign_speakers(
    segments: list[TranscriptSegment], turns: list[SpeakerTurn]
) -> list[TranscriptSegment]:
    """Attach speaker labels to transcript segments by temporal overlap.

    A segment gets the speaker who holds the most of its duration. Ties and
    no-overlap leave the label unset rather than guessing, because a wrong
    attribution in a meeting record is costlier than a missing one — and speaker
    assignment error is itself a reported metric (§4).
    """
    if not turns:
        return segments

    for seg in segments:
        best_label, best_overlap = None, 0.0
        for turn in turns:
            if turn.start >= seg.end:
                break  # turns are sorted; nothing later can overlap
            overlap = min(seg.end, turn.end) - max(seg.start, turn.start)
            if overlap > best_overlap:
                best_overlap, best_label = overlap, turn.speaker
        # Require a third of the segment to be covered before labelling it.
        if best_label and best_overlap >= max(0.25, 0.33 * seg.duration):
            seg.speaker = best_label
    return segments


@dataclass
class SpeakerRegistry:
    """Provisional-label -> account mappings, with their provenance recorded.

    `basis` is always "asserted": the host or a participant claims that a voice
    label belongs to an account. Nothing here verifies a voice, and the type
    keeps that distinction visible to anything that consumes it (§2).
    """

    mapping: dict[str, str] = field(default_factory=dict)
    basis: dict[str, str] = field(default_factory=dict)

    def assert_identity(self, label: str, account: str, by: str = "host") -> None:
        self.mapping[label] = account
        self.basis[label] = f"asserted by {by}"

    def clear(self, label: str) -> None:
        self.mapping.pop(label, None)
        self.basis.pop(label, None)

    def display_name(self, label: str | None) -> str:
        if not label:
            return "Unknown speaker"
        return self.mapping.get(label, label)

    def apply(self, segments: list[TranscriptSegment]) -> None:
        """No-op by design: display names are resolved at render time.

        Overwriting `segment.speaker` would destroy the diarizer's output and
        make the speaker-error metric unmeasurable after a remapping.
        """
        return None

    def to_dict(self) -> dict:
        return {
            "mapping": dict(self.mapping),
            "basis": dict(self.basis),
            "note": "Account mappings are human assertions, not voice verification.",
        }
