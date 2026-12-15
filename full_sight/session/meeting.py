"""Meeting session: the object the whole prototype revolves around.

One session holds the uploaded documents, the retrieval index, the live
transcript, the participants and their individual Caption language choices, and
the post-meeting summary.

Two design points worth stating:

* One host supplies audio; every participant reads from the same transcript
  (§2). So ASR runs exactly once per meeting, and language choice is a *render*
  decision, not a second recognition pass.

* Translation is lazy and cached per segment. A participant reading English only
  pays for the Arabic segments they actually see, and a participant switching
  language mid-meeting pays nothing for what is already translated.
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..asr.streaming import CaptionUpdate, StreamingTranscriber
from ..asr.terms import meeting_terms, read_glossary
from ..asr.whisper_backend import load_asr
from ..config import settings
from ..diarize.diarizer import Diarizer, SpeakerRegistry, assign_speakers
from ..ingest.extract import extract_document
from ..llm import tasks as llm_tasks
from ..llm.verify import verify_summary
from ..retrieval.store import PassageStore
from ..types import (
    AgendaItem,
    Answer,
    ExtractedDocument,
    MeetingSummary,
    TranscriptSegment,
    _uid,
)
from ..utils import detect_language
from . import persistence

log = logging.getLogger(__name__)

Listener = Callable[[dict[str, Any]], None]


@dataclass
class Participant:
    id: str
    account: str
    is_host: bool = False
    caption_language: str = "original"
    """The one Caption language control: 'original' | 'ar' | 'en' (§2)."""
    joined_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "account": self.account, "is_host": self.is_host,
            "caption_language": self.caption_language,
        }


class MeetingSession:
    """State and behaviour for one meeting."""

    def __init__(
        self,
        title: str = "Untitled meeting",
        session_id: str | None = None,
        scheduled_start: float | None = None,
        scheduled_end: float | None = None,
        organizer: str | None = None,
        place: str | None = None,
        invitees: list[str] | None = None,
        team_id: str | None = None,
        confirmed: bool = True,
    ) -> None:
        self.id = session_id or _uid("mtg")
        self.title = title
        self.created_at = time.time()
        self.state = "prepared"  # prepared | live | paused | ended | cancelled
        self.scheduled_start = scheduled_start
        """Epoch seconds. None means the meeting has no fixed time — an ad hoc
        room a user can enter whenever, which is the calendar's "no time" case."""
        self.scheduled_end = scheduled_end
        self.organizer = organizer
        """The account that scheduled the meeting, shown on its calendar entry.
        Access and organizer controls are checked against authenticated identity."""
        self.place = place
        """Free text: a room name, a video-call link, or both. Not validated —
        whatever the organizer puts here is what participants are shown."""
        self.team_id = team_id
        """Set when this was scheduled for a whole team. The members were copied
        into `invitees` at that moment; this records which team they came from."""
        self.invitees: list[str] = list(dict.fromkeys(invitees or []))
        """Accounts the organizer named at scheduling time. Informational, like
        `organizer`, it determines which authenticated accounts may read records."""
        self.confirmed = confirmed
        """False while the organizer is still preparing documents and agenda in
        the scheduling dialog. Until confirmed, only the organizer can see it."""
        self.declined_by: set[str] = set()
        """Accounts that declined this meeting. Per-account, not global: it
        drives one dashboard's "Declined" section for the account that acted,
        never hides the meeting from anyone else's."""

        self.store = PassageStore()
        self.documents: list[ExtractedDocument] = []
        self.agenda: list[AgendaItem] = []

        self.segments: list[TranscriptSegment] = []
        self.partial: str = ""
        self.questions: list[Answer] = []
        self.private_history: dict[str, list[dict]] = {}
        self.agenda_status = "draft"
        self.main_document: str | None = None
        self.presentation = {"filename": None, "page": 1}
        self.highlights: list[dict] = []
        self._audio_lock = threading.Lock()
        """Lines the organizer pinned during the meeting as decisions or key
        points, so the room shows a running list before any summary exists."""
        self._index_ready = True
        self._capture_offset = 0.0
        self._ending = False
        self.summary: MeetingSummary | None = None

        self.participants: dict[str, Participant] = {}
        self.speakers = SpeakerRegistry()

        self._transcriber: StreamingTranscriber | None = None
        self._source = None
        self._thread: threading.Thread | None = None
        self._listeners: list[Listener] = []
        self._lock = threading.RLock()
        self._recording: list[np.ndarray] = []
        self._recording_path: Path | None = None
        self.asr_condition = settings.asr_condition
        self.restored_transcript: str | None = None
        """Transcript text loaded from the database for a finished meeting,
        whose in-memory segment objects died with the process that made them."""

    @property
    def status(self) -> str:
        """Calendar lifecycle status, independent of the capture `state`.

        'scheduled' before the planned start, 'ready' once that time has passed
        (or none was set) but capture has not begun, then 'live' / 'ended' track
        `state` directly — so the calendar can show where a meeting stands
        without the viewer needing to know about capture internals.
        """
        if self.state == "live":
            return "live"
        if self.state in ("ended", "paused", "cancelled"):
            return self.state
        if self.scheduled_start and self.scheduled_start > time.time():
            return "scheduled"
        return "ready"

    # ---------------- events ----------------

    def add_listener(self, fn: Listener) -> None:
        with self._lock:
            self._listeners.append(fn)

    def remove_listener(self, fn: Listener) -> None:
        with self._lock:
            if fn in self._listeners:
                self._listeners.remove(fn)

    # Events that change only runtime state, never the stored record. Captions
    # partial hypotheses are ephemeral. Committed segments are durable so a
    # crash cannot erase the transcript already shown to participants.
    _EPHEMERAL_EVENTS = {"partial", "participants"}

    def _emit(self, event: dict[str, Any]) -> None:
        """Broadcast to every connected participant, and persist the record.

        Persistence hangs off emit rather than off each mutating method so a
        newly added mutation cannot silently forget to save: if it tells anyone
        it happened, it is stored.

        A failing listener is dropped, never propagated: one closed browser tab
        must not stop the meeting.
        """
        if event.get("type") not in self._EPHEMERAL_EVENTS:
            persistence.save_meeting(self)

        with self._lock:
            listeners = list(self._listeners)
        for fn in listeners:
            try:
                fn(event)
            except Exception:
                log.debug("listener failed; removing", exc_info=True)
                self.remove_listener(fn)

    # ---------------- participants ----------------

    def join(self, account: str, is_host: bool = False) -> Participant:
        with self._lock:
            # Organizer identity is fixed at scheduling time, never first-join order.
            is_host = bool(self.organizer and account.lower() == self.organizer.lower())
            p = Participant(id=_uid("p"), account=account, is_host=is_host)
            self.participants[p.id] = p
            # Entering is an affirmative response; it withdraws a prior decline
            # so the meeting does not stay parked in "Declined" after joining it.
            self.declined_by.discard(account)
        self._emit({"type": "participants", "participants": self.participant_list()})
        return p

    def decline(self, account: str) -> None:
        """Record that `account` will not attend. Reversible, and does not
        remove or alter the meeting for anyone else — see `declined_by`."""
        account = account.strip()
        if not account:
            raise ValueError("account is required")
        with self._lock:
            self.declined_by.add(account)
        self._emit({"type": "declined", "account": account, "declined": True})

    def undecline(self, account: str) -> None:
        account = account.strip()
        with self._lock:
            self.declined_by.discard(account)
        self._emit({"type": "declined", "account": account, "declined": False})

    def leave(self, participant_id: str) -> None:
        with self._lock:
            self.participants.pop(participant_id, None)
        self._emit({"type": "participants", "participants": self.participant_list()})

    def participant_list(self) -> list[dict]:
        with self._lock:
            return [p.to_dict() for p in self.participants.values()]

    def set_caption_language(self, participant_id: str, language: str) -> list[dict]:
        """Change one participant's caption language and return their backlog.

        Returns the whole transcript in the new language so the client can
        repaint rather than reload.
        """
        if language not in ("original", "ar", "en"):
            raise ValueError(f"unsupported caption language: {language!r}")
        with self._lock:
            p = self.participants.get(participant_id)
            if p is None:
                raise KeyError(participant_id)
            p.caption_language = language
        return self.transcript_for(language)

    # ---------------- documents ----------------

    def add_document(self, path: str | Path, role: str | None = None) -> ExtractedDocument:
        """Read and index a document.

        `role` is "main" (the document shown to everyone in the room) or
        "supporting" (read by the AI for questions, never put on screen by
        default). Without a role the first document becomes main, as before
        roles were chosen at upload.
        """
        import hashlib

        path = Path(path)
        doc = extract_document(path, doc_id=hashlib.sha256(path.name.encode()).hexdigest()[:16])
        if doc.error:
            return doc
        with self._lock:
            self.documents = [d for d in self.documents if d.filename != doc.filename]
            self.documents.append(doc)
            if role == "main" or (role is None and self.main_document is None):
                self.main_document = doc.filename
            elif role == "supporting" and self.main_document == doc.filename:
                self.main_document = None   # a replacement uploaded as supporting
            self._index_ready = False
            self.invalidate_agenda()
        self._emit({"type": "documents"})
        return doc

    def ensure_index(self) -> None:
        with self._lock:
            if self._index_ready:
                return
            store = PassageStore()
            for doc in self.documents:
                store.add(doc.units)
            for seg in self.segments:
                store.add_transcript_segment(seg)
            self.store = store
            self._index_ready = True

    def set_document_role(self, filename: str, role: str) -> None:
        """Make a document the main one, or demote it to supporting."""
        if role not in ("main", "supporting"):
            raise ValueError("role must be 'main' or 'supporting'")
        with self._lock:
            if not any(d.filename == filename for d in self.documents):
                raise KeyError(filename)
            if role == "main":
                self.main_document = filename
            elif self.main_document == filename:
                self.main_document = None
            self.invalidate_agenda()
        self._emit({"type": "documents"})

    def invalidate_agenda(self) -> None:
        self.agenda_status = "needs_review" if self.agenda else "draft"

    def remove_document(self, filename: str) -> None:
        with self._lock:
            self.documents = [d for d in self.documents if d.filename != filename]
            if self.main_document == filename:
                # Never promote a supporting document onto everyone's screen.
                self.main_document = None
            self._index_ready = False
            self.invalidate_agenda()
            if self.presentation["filename"] == filename:
                self.presentation = {"filename": None, "page": 1}
        self._emit({"type": "documents"})

    def can_access(self, account: str) -> bool:
        allowed = [self.organizer] if not self.confirmed else [self.organizer, *self.invitees]
        return account.lower() in {a.lower() for a in allowed if a}

    def for_viewer(self, account: str) -> dict:
        data = self.to_dict()
        if account.lower() != (self.organizer or "").lower():
            if self.agenda_status != "approved":
                data["agenda"] = []
            if self.summary and not self.summary.approved:
                data["summary"] = None
        return data

    def document_list(self) -> list[dict]:
        return [
            {
                "filename": d.filename, "pages": d.page_count,
                "role": "main" if d.filename == self.main_document else "supporting",
                "units": len(d.units), "chars": d.chars,
                "ocr_pages": d.ocr_pages, "error": d.error,
            }
            for d in self.documents
        ]

    def build_agenda(self, n_items: int = 5) -> list[AgendaItem]:
        self.ensure_index()
        self.agenda = llm_tasks.generate_agenda(self.store, n_items=n_items)
        self.agenda_status = "draft"
        self._emit({"type": "agenda", "agenda": self.agenda_list()})
        return self.agenda

    def rewrite_agenda(self, instruction: str) -> list[AgendaItem]:
        """Replace the agenda with the model's rewrite; a failed rewrite keeps it."""
        self.ensure_index()
        items = llm_tasks.rewrite_agenda(self.store, self.agenda, instruction)
        if items:
            self.agenda = items
            self.agenda_status = "draft"
            self._emit({"type": "agenda", "agenda": self.agenda_list()})
        return items

    def agenda_list(self) -> list[dict]:
        return [
            {
                "id": a.id, "title_ar": a.title_ar, "title_en": a.title_en,
                "detail_ar": a.detail_ar, "detail_en": a.detail_en,
                "citations": a.citations, "edited": a.edited,
                "covered": a.covered,
            }
            for a in self.agenda
        ]

    def set_agenda_covered(self, item_id: str, covered: bool) -> AgendaItem | None:
        """Progress through the agenda; unlike an edit it keeps the approval."""
        for a in self.agenda:
            if a.id == item_id:
                a.covered = bool(covered)
                self._emit({"type": "agenda"})
                return a
        return None

    def add_highlight(self, segment_id: str, kind: str, by: str) -> dict:
        if kind not in ("decision", "note"):
            raise ValueError("kind must be 'decision' or 'note'")
        with self._lock:
            seg = next((s for s in self.segments if s.id == segment_id), None)
        if seg is None:
            raise KeyError(segment_id)
        existing = next((h for h in self.highlights if h["segment_id"] == segment_id), None)
        if existing:
            existing["kind"] = kind
            self._emit({"type": "highlights"})
            return existing
        item = {
            "id": _uid("hl"), "segment_id": seg.id, "kind": kind,
            "text": seg.text, "timestamp": seg.timestamp(), "start": seg.start,
            "speaker": self.speakers.display_name(seg.speaker), "by": by,
        }
        self.highlights.append(item)
        self._emit({"type": "highlights"})
        return item

    def remove_highlight(self, highlight_id: str) -> bool:
        before = len(self.highlights)
        self.highlights = [h for h in self.highlights if h["id"] != highlight_id]
        if len(self.highlights) == before:
            return False
        self._emit({"type": "highlights"})
        return True

    def set_action_done(self, index: int, done: bool) -> None:
        if self.summary is None or not self.summary.approved:
            raise RuntimeError("only approved action items can be tracked")
        if not 0 <= index < len(self.summary.actions):
            raise IndexError(index)
        self.summary.actions[index].done = bool(done)
        self._emit({"type": "summary"})

    def edit_agenda_item(self, item_id: str, **fields) -> AgendaItem | None:
        """The agenda is editable by design (§2); an edit is marked as such."""
        for a in self.agenda:
            if a.id == item_id:
                for k in ("title_ar", "title_en", "detail_ar", "detail_en"):
                    if k in fields and fields[k] is not None:
                        setattr(a, k, str(fields[k]))
                a.edited = True
                self.invalidate_agenda()
                self._emit({"type": "agenda", "agenda": self.agenda_list()})
                return a
        return None

    def remove_agenda_item(self, item_id: str) -> bool:
        before = len(self.agenda)
        self.agenda = [a for a in self.agenda if a.id != item_id]
        if len(self.agenda) == before:
            return False
        self.invalidate_agenda()
        self._emit({"type": "agenda", "agenda": self.agenda_list()})
        return True

    # ---------------- live capture ----------------

    def start(self, source, record: bool = False) -> None:  # noqa: ANN001
        """Begin transcribing from `source` on a background thread."""
        with self._lock:
            if self.state not in ("prepared", "paused"):
                raise RuntimeError("only prepared or paused meetings can start capture")
            if self._thread and self._thread.is_alive():
                raise RuntimeError("previous capture is still stopping")
            self._capture_offset = max((s.end for s in self.segments), default=0.0)
            self._ending = False
            self.state = "live"
            self._source = source
            self._recording = (self._recording or []) if record else None

        try:
            asr = load_asr(self.asr_condition)
            self._transcriber = StreamingTranscriber(asr=asr)
            if settings.asr_term_prompt:
                self._transcriber.terms = meeting_terms(
                    [u for doc in self.documents for u in doc.units],
                    self.agenda, read_glossary(settings.asr_glossary_path))
                log.info("asr term prompt: %s", self._transcriber.terms)
        except Exception:
            self.state = "paused" if self.segments else "prepared"
            source.close()
            raise
        self._emit({"type": "state", "state": "live", "asr_condition": self.asr_condition})

        self._thread = threading.Thread(target=self._run_capture, daemon=True)
        self._thread.start()

    def _run_capture(self) -> None:
        try:
            wrapped = _RecordingSource(self._source, self._recording)
            for update in self._transcriber.run(wrapped):
                self._on_update(update)
        except Exception as exc:
            log.exception("capture loop failed")
            self._emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            self._finish_capture()

    def _on_update(self, update: CaptionUpdate) -> None:
        with self._lock:
            self.partial = update.partial
            for seg in update.final:
                seg.start += self._capture_offset
                seg.end += self._capture_offset
                self.segments.append(seg)

        for seg in update.final:
            # Index committed speech so it can answer questions (§2).
            try:
                self.store.add_transcript_segment(seg)
            except Exception:
                log.debug("failed to index segment", exc_info=True)
            self._translate_for_audience(seg)
            self._emit({
                "type": "segment",
                "segment": self._segment_payload(seg),
            })

        if update.partial:
            self._emit({
                "type": "partial",
                "text": update.partial,
                "start": update.partial_start + self._capture_offset,
                "audio_time": update.audio_time,
            })

    def _translate_for_audience(self, seg: TranscriptSegment) -> None:
        """Translate only into languages someone is actually reading.

        Nobody on English captions means no English translation is computed —
        the point of caching on the segment.
        """
        with self._lock:
            wanted = {
                p.caption_language for p in self.participants.values()
                if p.caption_language in ("ar", "en")
            }
        with self._lock:
            # The segment before this one, for context. Passed as an object so
            # its cached translation can be reused as a completed example.
            idx = next(
                (i for i in range(len(self.segments) - 1, -1, -1)
                 if self.segments[i].id == seg.id),
                None,
            )
            previous = self.segments[idx - 1] if idx and idx > 0 else None

        for target in wanted:
            if target in seg.translations:
                continue
            if target == "en" and detect_language(seg.text) == target:
                seg.translations[target] = seg.text
                continue
            try:
                llm_tasks.translate_segment(seg, target, previous=previous)
            except Exception:
                log.warning("translation to %s failed", target, exc_info=True)
                seg.translations[target] = seg.text

    def _segment_payload(self, seg: TranscriptSegment) -> dict:
        """One wire format carrying every language, so each client picks locally."""
        return {
            "id": seg.id,
            "start": seg.start,
            "end": seg.end,
            "timestamp": seg.timestamp(),
            "speaker": seg.speaker,
            "speaker_display": self.speakers.display_name(seg.speaker),
            "language": seg.language,
            "asr_condition": seg.asr_condition,
            "text": {
                "original": seg.text,
                "ar": seg.translations.get("ar", ""),
                "en": seg.translations.get("en", ""),
            },
        }

    def ensure_translation(self, language: str) -> None:
        """Backfill a language a participant just switched to."""
        if language not in ("ar", "en"):
            return
        with self._lock:
            pending = [s for s in self.segments if language not in s.translations]
        previous = None
        for seg in pending:
            try:
                llm_tasks.translate_segment(seg, language, previous=previous)
            except Exception:
                seg.translations[language] = seg.text
            previous = seg

    def transcript_for(self, language: str) -> list[dict]:
        self.ensure_translation(language)
        with self._lock:
            segments = list(self.segments)
        return [self._segment_payload(s) for s in segments]

    def stop(self) -> None:
        with self._lock:
            if self.state != "live":
                return
        if self._transcriber:
            self._transcriber.stop()
        if self._source:
            # Best effort: a source that fails to close must not block the stop.
            with contextlib.suppress(Exception):
                self._source.close()
        if self._thread:
            self._thread.join(timeout=20)

    def _finish_capture(self) -> None:
        with self._lock:
            self.state = "ended" if self._ending else "paused"
            self.partial = ""
        self._save_recording()
        self._emit({
            "type": "state", "state": self.state,
            "latency": self.latency_stats(),
        })

    def _save_recording(self) -> None:
        if not self._recording:
            return
        try:
            import soundfile as sf

            pcm = np.concatenate(self._recording)
            path = settings.recordings_dir / f"{self.id}.wav"
            sf.write(path, pcm, settings.sample_rate)
            self._recording_path = path
            log.info("saved recording: %s (%.1fs)", path, len(pcm) / settings.sample_rate)
        except Exception:
            log.exception("failed to save recording")

    # ---------------- questions ----------------

    def ask(self, question: str, asked_by: str | None = None) -> Answer:
        """Persist the answer for the requesting account; never broadcast it."""
        self.ensure_index()
        answer = llm_tasks.answer_question(question, self.store)
        record = {
            "question": answer.question, "available": answer.available,
            "answer": answer.text, "text": answer.text, "citations": answer.citations,
            "language": answer.language, "created_at": time.time(),
            "evidence": [
                {"id": h.passage.id, "citation": h.passage.citation(),
                 "score": round(h.score, 3), "excerpt": h.passage.text[:600],
                 "source": h.passage.source, "locator": h.passage.locator,
                 "kind": h.passage.kind, "start": h.passage.meta.get("start"),
                 "page": int((re.search(r"(?:p\.|slide)\s*(\d+)", h.passage.locator) or [None, "1"])[1])}
                for h in answer.supporting
            ],
        }
        with self._lock:
            self.private_history.setdefault(asked_by or "local", []).append(record)
            persistence.save_meeting(self)
        return answer

    def end(self) -> None:
        if self.state in ("ended", "cancelled"):
            raise RuntimeError("meeting already ended or cancelled")
        self._ending = True
        self.stop()
        if self._thread and self._thread.is_alive():
            raise RuntimeError("capture is still stopping; try again shortly")
        self.state = "ended"
        self._emit({"type": "state", "state": "ended"})
        self.build_summary()

    def correct_segment(self, segment_id: str, text: str) -> None:
        with self._lock:
            segment = next((s for s in self.segments if s.id == segment_id), None)
            if segment is None:
                raise KeyError(segment_id)
            segment.text = text
            segment.translations.clear()
            self._index_ready = False
            if self.summary:
                self.summary.approved = False
                self.summary.audio_ar = self.summary.audio_en = None
                self.summary.flags = verify_summary(self.summary, list(self.segments))
        self._emit({"type": "segment", "segment": self._segment_payload(segment)})
        if self.summary:
            self._emit({"type": "summary", "summary": self.summary_dict()})

    # ---------------- post-meeting ----------------

    def diarize(self, num_speakers: int | None = None) -> int:
        """Run diarization over the saved recording and label segments.

        Returns the number of distinct speakers found; 0 means diarization was
        unavailable or produced nothing, and captions simply stay unlabelled.
        """
        if not self._recording_path or not self._recording_path.exists():
            log.warning("no recording to diarize")
            return 0
        d = Diarizer()
        if not d.available:
            log.warning("pyannote.audio not installed; skipping diarization")
            return 0
        turns = d.diarize(self._recording_path, num_speakers=num_speakers)
        d.unload()
        if not turns:
            return 0
        with self._lock:
            assign_speakers(self.segments, turns)
        labels = sorted({t.speaker for t in turns})
        self._emit({
            "type": "speakers",
            "labels": labels,
            "transcript": [self._segment_payload(s) for s in self.segments],
        })
        return len(labels)

    def map_speaker(self, label: str, account: str, by: str = "host") -> dict:
        self.speakers.assert_identity(label, account, by=by)
        self._emit({
            "type": "speakers",
            "mapping": self.speakers.to_dict(),
            "transcript": [self._segment_payload(s) for s in self.segments],
        })
        return self.speakers.to_dict()

    def build_summary(self) -> MeetingSummary:
        with self._lock:
            segments = list(self.segments)
        self.summary = llm_tasks.summarise_meeting(segments, reference=self.reference_terms())
        self._emit({"type": "summary", "summary": self.summary_dict()})
        return self.summary

    def people(self) -> list[dict]:
        """Organizer and invitees with display names from the directory."""
        accounts = list(dict.fromkeys(a for a in [self.organizer, *self.invitees] if a))
        try:
            from ..directory.users import UserDirectory

            directory = UserDirectory()
            users = {a: directory.get(a) for a in accounts}
        except Exception:  # noqa: BLE001 - names are a nicety, never a failure
            users = {}
        return [{"account": a, "name": (users.get(a).name if users.get(a) else a),
                 "organizer": a == self.organizer} for a in accounts]

    def reference_terms(self) -> str:
        """Spellings the summary may use to fix misheard names and terms."""
        names = [n for n in [self.title, *(p["name"] for p in self.people())] if n]
        terms = meeting_terms([u for doc in self.documents for u in doc.units],
                              self.agenda, read_glossary(settings.asr_glossary_path), max_chars=600)
        return ", ".join(filter(None, [", ".join(dict.fromkeys(names)), terms]))

    def edit_summary(self, payload: dict) -> MeetingSummary:
        """Apply the reviewer's edits. Any edit resets approval."""
        if self.summary is None:
            self.summary = MeetingSummary()
        s = self.summary
        for key in ("topics_ar", "topics_en", "decisions_ar", "decisions_en",
                    "topic_details_ar", "topic_details_en"):
            if key in payload and isinstance(payload[key], list):
                setattr(s, key, [str(x) for x in payload[key]])
        for key in ("overview_ar", "overview_en"):
            if key in payload and isinstance(payload[key], str):
                setattr(s, key, payload[key].strip())
        if "actions" in payload and isinstance(payload["actions"], list):
            from ..types import ActionItem

            s.actions = [
                ActionItem(
                    description_ar=str(a.get("description_ar", "")),
                    description_en=str(a.get("description_en", "")),
                    owner=(str(a["owner"]) if a.get("owner") else None),
                    due=(str(a.get("due") or a.get("due_en") or a.get("due_ar") or "") or None),
                    due_en=(str(a["due_en"]) if a.get("due_en") else None),
                    due_ar=(str(a["due_ar"]) if a.get("due_ar") else None),
                    citations=[str(c) for c in a.get("citations", [])],
                    done=bool(a.get("done", False)),
                )
                for a in payload["actions"] if isinstance(a, dict)
            ]
        if "decision_citations" in payload and isinstance(payload["decision_citations"], list):
            s.decision_citations = [
                [str(c) for c in (cites if isinstance(cites, list) else [])]
                for cites in payload["decision_citations"]
            ]
        # Drop the editor's blank lines so decision text and citations stay paired.
        n = max(len(s.decisions_en), len(s.decisions_ar))
        s.decision_citations = (s.decision_citations + [[]] * n)[:n]
        with self._lock:
            segments = list(self.segments)
        # Re-check after every edit: a reviewer can introduce a wrong figure too.
        s.flags = verify_summary(s, segments)
        s.approved = False
        s.audio_ar = s.audio_en = None
        self._emit({"type": "summary", "summary": self.summary_dict()})
        return s

    def approve_summary(self) -> MeetingSummary:
        """Explicit human approval — the gate TTS checks (§2)."""
        if self.summary is None:
            raise RuntimeError("no summary to approve")
        self.summary.approved = True
        self._emit({"type": "summary", "summary": self.summary_dict()})
        return self.summary

    def synthesise_summary(self, languages: tuple[str, ...] = ("ar", "en")) -> dict[str, str]:
        if self.summary is None or not self.summary.approved:
            raise RuntimeError("summary must be reviewed and approved before synthesis")
        # A second click while audio is being made must not start a parallel run.
        if not self._audio_lock.acquire(blocking=False):
            raise RuntimeError("audio is already being generated for this meeting; wait for it to finish")
        try:
            return self._synthesise_summary(languages)
        finally:
            self._audio_lock.release()

    def _synthesise_summary(self, languages: tuple[str, ...]) -> dict[str, str]:
        from ..tts.synth import summary_to_speech_text, synthesise

        snapshot = copy.deepcopy(self.summary)
        out: dict[str, str] = {}
        for lang in languages:
            text = summary_to_speech_text(snapshot, lang)
            path = synthesise(
                text, lang,
                settings.outputs_dir / f"{self.id}_{_uid('summary')}_{lang}.mp3",
                approved=True,
            )
            out[lang] = str(path)
        with self._lock:
            if self.summary != snapshot or not self.summary.approved:
                raise RuntimeError("summary changed during synthesis; review and approve the current text again")
            for lang, path in out.items():
                setattr(self.summary, f"audio_{lang}", path)
        self._emit({"type": "summary", "summary": self.summary_dict()})
        return out

    def summary_dict(self) -> dict | None:
        s = self.summary
        if s is None:
            return None
        return {
            "overview_ar": s.overview_ar, "overview_en": s.overview_en,
            "topics_ar": s.topics_ar, "topics_en": s.topics_en,
            "topic_details_ar": s.topic_details_ar, "topic_details_en": s.topic_details_en,
            "decisions_ar": s.decisions_ar, "decisions_en": s.decisions_en,
            "decision_citations": s.decision_citations,
            "flags": s.flags,
            "actions": [
                {
                    "description_ar": a.description_ar,
                    "description_en": a.description_en,
                    "owner": a.owner, "due": a.due, "due_en": a.due_en, "due_ar": a.due_ar,
                    "citations": a.citations,
                    "done": a.done,
                }
                for a in s.actions
            ],
            "approved": s.approved,
            "audio_ar": Path(s.audio_ar).name if s.audio_ar else None,
            "audio_en": Path(s.audio_en).name if s.audio_en else None,
        }

    # ---------------- reporting ----------------

    def latency_stats(self) -> dict:
        return self._transcriber.latency_stats() if self._transcriber else {}

    def to_dict(self) -> dict:
        return {
            "id": self.id, "title": self.title, "state": self.state,
            "status": self.status,
            "created_at": self.created_at,
            "scheduled_start": self.scheduled_start,
            "scheduled_end": self.scheduled_end,
            "organizer": self.organizer,
            "place": self.place,
            "team_id": self.team_id,
            "invitees": list(self.invitees),
            "declined_by": sorted(self.declined_by),
            "confirmed": self.confirmed,
            "asr_condition": self.asr_condition,
            "documents": self.document_list(),
            "agenda": self.agenda_list(),
            "agenda_status": self.agenda_status,
            "presentation": dict(self.presentation),
            "highlights": list(self.highlights),
            "participants": self.participant_list(),
            "segments": len(self.segments),
            "summary": self.summary_dict(),
            "speakers": self.speakers.to_dict(),
            "latency": self.latency_stats(),
            "indexed_passages": len(self.store),
        }

    def export(self, directory: str | Path | None = None) -> Path:
        """Write the whole meeting record to disk for the evaluation set."""
        directory = Path(directory or settings.outputs_dir) / self.id
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "meeting.json").write_text(
            json.dumps(
                {
                    **self.to_dict(),
                    "transcript": [s.to_dict() for s in self.segments],

                },
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )
        (directory / "transcript.txt").write_text(
            "\n".join(
                f"[{s.timestamp()}] {self.speakers.display_name(s.speaker)}: {s.text}"
                for s in self.segments
            ),
            encoding="utf-8",
        )
        self.store.save(directory / "index")
        return directory


class _RecordingSource:
    """Tee an AudioSource into a buffer so the meeting can be diarized later."""

    def __init__(self, source, sink: list | None) -> None:  # noqa: ANN001
        self._source = source
        self._sink = sink
        self.sample_rate = source.sample_rate

    def frames(self):
        for block in self._source.frames():
            if self._sink is not None:
                self._sink.append(block.copy())
            yield block

    def close(self) -> None:
        self._source.close()


class SessionManager:
    """The live registry, backed by the database.

    Sessions are held in memory because that is where their machinery lives —
    threads, websocket listeners, the ASR buffer. The database holds their
    record, so `load()` on startup refills the catalogue a user browses and a
    restart no longer looks like data loss.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, MeetingSession] = {}
        self._lock = threading.RLock()
        self._loaded = False

    def load(self) -> int:
        """Restore the stored catalogue. Idempotent; called at app startup."""
        with self._lock:
            if self._loaded:
                return len(self._sessions)
            self._loaded = True
        restored = persistence.load_meetings(
            lambda **kw: MeetingSession(**kw)
        )
        with self._lock:
            for session in restored:
                self._sessions.setdefault(session.id, session)
        if restored:
            log.info("restored %d meeting(s) from the database", len(restored))
        return len(restored)

    def create(
        self,
        title: str = "Untitled meeting",
        scheduled_start: float | None = None,
        scheduled_end: float | None = None,
        organizer: str | None = None,
        place: str | None = None,
        invitees: list[str] | None = None,
        team_id: str | None = None,
        confirmed: bool = True,
    ) -> MeetingSession:
        s = MeetingSession(
            title=title, scheduled_start=scheduled_start,
            scheduled_end=scheduled_end, organizer=organizer,
            place=place, invitees=invitees, team_id=team_id, confirmed=confirmed,
        )
        with self._lock:
            self._sessions[s.id] = s
        persistence.save_meeting(s)
        return s

    def get(self, session_id: str) -> MeetingSession:
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(session_id)
            return self._sessions[session_id]

    def list(self) -> list[dict]:
        """A calendar-sized summary per meeting — no per-item model work."""
        with self._lock:
            return [
                {
                    "id": s.id, "title": s.title, "state": s.state,
                    "status": s.status, "created_at": s.created_at,
                    "scheduled_start": s.scheduled_start,
                    "scheduled_end": s.scheduled_end,
                    "organizer": s.organizer,
                    "place": s.place,
                    "team_id": s.team_id,
                    "invitees": list(s.invitees),
                    "declined_by": sorted(s.declined_by),
                    "confirmed": s.confirmed,
                    "participants": len(s.participants),
                    "segments": len(s.segments),
                    "has_summary": s.summary is not None,
                }
                for s in self._sessions.values()
                # A draft discarded from the scheduling dialog was never a meeting.
                if s.confirmed or s.state != "cancelled"
            ]

    def delete(self, session_id: str) -> None:
        with self._lock:
            s = self._sessions.pop(session_id, None)
        if s:
            s.stop()
        persistence.delete_meeting(session_id)


manager = SessionManager()
