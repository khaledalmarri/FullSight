"""Shared data types.

These are the contracts between stages. Every object that reaches a participant
carries provenance: a transcript segment knows which model condition produced it,
an answer knows which passages support it, an agenda item knows its source span.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Language = Literal["ar", "en", "mixed", "unknown"]


def _uid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


# --------------------------------------------------------------------------- #
# Documents and retrieval
# --------------------------------------------------------------------------- #

@dataclass
class Passage:
    """A retrievable span of an uploaded document, or of the live transcript."""

    id: str
    text: str
    source: str
    """Display name of the origin: a filename, or "transcript"."""
    locator: str
    """Human-readable pointer the UI can show: "p. 4", "slide 7", "12:03"."""
    kind: Literal["document", "transcript"] = "document"
    language: Language = "unknown"
    ocr: bool = False
    """True if this text came from OCR, so its reliability is lower."""
    order: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def citation(self) -> str:
        return f"{self.source} ({self.locator})"


@dataclass
class RetrievedPassage:
    passage: Passage
    score: float


@dataclass
class ExtractedDocument:
    """Result of ingesting one uploaded file."""

    filename: str
    path: str
    units: list[Passage]
    """Pre-chunk units: one per page / slide / paragraph block."""
    page_count: int = 0
    ocr_pages: list[int] = field(default_factory=list)
    chars: int = 0
    error: str | None = None


# --------------------------------------------------------------------------- #
# Speech
# --------------------------------------------------------------------------- #

@dataclass
class TranscriptSegment:
    """One committed stretch of speech.

    `text` is always the *original* spoken words. Translations are cached per
    target language, so switching Caption language never re-runs ASR.
    """

    id: str
    start: float
    end: float
    text: str
    language: Language = "unknown"
    speaker: str | None = None
    """Provisional label, e.g. "SPEAKER_01", until mapped to an account."""
    is_final: bool = False
    asr_condition: str = "baseline"
    """Which experimental arm produced this. Never lost; the eval needs it."""
    avg_logprob: float | None = None
    translations: dict[str, str] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    first_audio_at: float | None = None
    """Wall clock when the audio for `end` arrived, for latency measurement."""

    @property
    def duration(self) -> float:
        return self.end - self.start

    def timestamp(self) -> str:
        m, s = divmod(int(self.start), 60)
        return f"{m:02d}:{s:02d}"

    def display(self, language: str) -> str:
        """Text as the participant asked to see it (proposal §2)."""
        if language == "original":
            return self.text
        return self.translations.get(language, self.text)

    def to_passage(self) -> Passage:
        return Passage(
            id=f"tr_{self.id}",
            text=self.text,
            source="transcript",
            locator=self.timestamp(),
            kind="transcript",
            language=self.language,
            meta={"speaker": self.speaker, "start": self.start, "end": self.end},
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SpeakerTurn:
    """A diarization output: who spoke when, before any account is attached."""

    start: float
    end: float
    speaker: str


# --------------------------------------------------------------------------- #
# LLM outputs
# --------------------------------------------------------------------------- #

@dataclass
class AgendaItem:
    id: str
    title_ar: str
    title_en: str
    detail_ar: str = ""
    detail_en: str = ""
    citations: list[str] = field(default_factory=list)
    """Passage ids, resolved to `Passage.citation()` for display."""
    edited: bool = False
    """Set when the organizer changes it; the agenda is editable by design."""
    covered: bool = False
    """Ticked by the organizer during the meeting once the item was discussed."""


@dataclass
class Answer:
    """An in-meeting answer. `available=False` is a first-class outcome."""

    question: str
    available: bool
    text: str
    citations: list[str] = field(default_factory=list)
    supporting: list[RetrievedPassage] = field(default_factory=list)
    language: str = "en"


@dataclass
class ActionItem:
    description_ar: str
    description_en: str
    owner: str | None = None
    """Only set when a name is stated explicitly; never inferred."""
    due: str | None = None
    citations: list[str] = field(default_factory=list)
    done: bool = False
    """Follow-up tracking after approval. Changing it does not reset approval:
    the agreed text is unchanged, only whether it has been carried out."""
    due_en: str | None = None
    due_ar: str | None = None
    """The deadline in each export language, so an English summary does not
    show "20 ديسمبر". `due` (the words as said) is the fallback. Kept last so
    positional construction of the older fields still works."""


@dataclass
class MeetingSummary:
    overview_ar: str = ""
    overview_en: str = ""
    """A short paragraph: what the meeting was for, what was covered, the outcome."""
    topics_ar: list[str] = field(default_factory=list)
    topics_en: list[str] = field(default_factory=list)
    topic_details_ar: list[str] = field(default_factory=list)
    topic_details_en: list[str] = field(default_factory=list)
    """What was said under each topic, parallel to topics_ar/_en ("" when none)."""
    decisions_ar: list[str] = field(default_factory=list)
    decisions_en: list[str] = field(default_factory=list)
    decision_citations: list[list[str]] = field(default_factory=list)
    """Transcript timestamps per decision, parallel to decisions_en/_ar."""
    actions: list[ActionItem] = field(default_factory=list)
    flags: list[dict] = field(default_factory=list)
    """Reviewer warnings from llm.verify: numbers not found in the cited speech,
    citations to no segment, Arabic/English disagreement. Advisory, never a gate."""
    approved: bool = False
    """TTS only runs on approved text (proposal §2: "the user reviews them")."""
    audio_ar: str | None = None
    audio_en: str | None = None
