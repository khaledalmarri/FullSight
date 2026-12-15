"""Saving and restoring the meeting catalogue.

The split this module enforces, and why it is not "just persist everything":

A `MeetingSession` is two things wearing one name. Part of it is a record — a
title, a time, a place, who was invited, the agenda and summary once drafted.
That part has to outlive the process, or the Dashboard is empty every time the
server restarts. The other part is machinery — websocket listeners, a capture
thread, a rolling audio buffer, an open ASR model. None of that survives its
process, and pretending otherwise by writing it to a table would only produce
rows that lie: a meeting marked `live` with nothing actually capturing.

So `save_meeting` writes the record, `load_meetings` rebuilds sessions from it,
and anything reloaded is forced out of `live` — because by definition whatever
was capturing it is gone.
"""

from __future__ import annotations

import logging
from dataclasses import asdict

from sqlalchemy import select

from ..db import get_session, init_db
from ..db.models import DocumentRow, MeetingRecordRow, MeetingRow
from ..types import AgendaItem, ExtractedDocument, Passage, TranscriptSegment

log = logging.getLogger(__name__)


def save_meeting(session) -> None:  # noqa: ANN001  (MeetingSession, circular import)
    """Upsert one meeting's record. Called after every mutation that a user
    would expect to still be there tomorrow."""
    try:
        with get_session() as db:
            row = db.get(MeetingRow, session.id)
            if row is None:
                row = MeetingRow(id=session.id, created_at=session.created_at)
                db.add(row)

            row.title = session.title
            row.scheduled_start = session.scheduled_start
            row.scheduled_end = session.scheduled_end
            row.organizer = session.organizer
            row.place = session.place
            row.team_id = session.team_id
            row.state = session.state
            row.asr_condition = session.asr_condition
            row.invitees = list(session.invitees)
            row.declined_by = sorted(session.declined_by)
            row.agenda = session.agenda_list()
            row.summary = session.summary_dict()
            row.speakers = session.speakers.to_dict()
            row.transcript_text = "\n".join(
                f"[{s.timestamp()}] {session.speakers.display_name(s.speaker)}: {s.text}"
                for s in session.segments
            ) or None

            record = db.get(MeetingRecordRow, session.id)
            if record is None:
                db.flush()
                record = MeetingRecordRow(meeting_id=session.id)
                db.add(record)
            record.content = {
                "version": 1,
                "segments": [seg.to_dict() for seg in session.segments],
                "documents": [asdict(doc) for doc in session.documents],
                "private_history": session.private_history,
                "agenda_status": session.agenda_status,
                "presentation": session.presentation,
                "main_document": session.main_document,
                "confirmed": session.confirmed,
                "highlights": session.highlights,
            }

            # Documents are replaced wholesale: the list is short and only
            # changes when someone uploads, so diffing would be more code than
            # it saves.
            for existing in list(row.documents):
                db.delete(existing)
            db.flush()
            for doc in session.documents:
                db.add(DocumentRow(
                    meeting_id=session.id, filename=doc.filename, path=doc.path,
                    page_count=doc.page_count, unit_count=len(doc.units),
                    chars=doc.chars, ocr_pages=list(doc.ocr_pages), error=doc.error,
                ))
    except Exception:
        # Persistence must never take a live meeting down with it: a failed
        # write costs the catalogue entry, not the meeting in progress.
        log.exception("failed to persist meeting %s", session.id)


def delete_meeting(meeting_id: str) -> None:
    try:
        with get_session() as db:
            row = db.get(MeetingRow, meeting_id)
            if row is not None:
                db.delete(row)
    except Exception:
        log.exception("failed to delete meeting %s", meeting_id)


def load_meetings(session_factory) -> list:  # noqa: ANN001
    """Rebuild every stored meeting. `session_factory(row)` makes the object."""
    init_db()
    try:
        with get_session() as db:
            rows = list(db.scalars(select(MeetingRow).order_by(MeetingRow.created_at)))
            return [_restore(row, session_factory, db.get(MeetingRecordRow, row.id)) for row in rows]
    except Exception:
        log.exception("failed to load meetings; starting with an empty catalogue")
        return []


def _restore(row: MeetingRow, session_factory, record=None):  # noqa: ANN001
    session = session_factory(
        session_id=row.id,
        title=row.title,
        scheduled_start=row.scheduled_start,
        scheduled_end=row.scheduled_end,
        organizer=row.organizer,
        place=row.place,
        team_id=row.team_id,
        invitees=list(row.invitees or []),
    )
    session.created_at = row.created_at
    # Whatever was capturing this meeting died with its process. Calling it
    # 'live' would promise a stream that does not exist.
    session.state = "paused" if row.state == "live" else row.state
    session.asr_condition = row.asr_condition or "baseline"
    session.declined_by = set(row.declined_by or [])
    session.restored_transcript = row.transcript_text

    session.agenda = [
        AgendaItem(
            id=item.get("id", ""),
            title_ar=item.get("title_ar", ""), title_en=item.get("title_en", ""),
            detail_ar=item.get("detail_ar", ""), detail_en=item.get("detail_en", ""),
            citations=list(item.get("citations", [])), edited=item.get("edited", False),
            covered=bool(item.get("covered", False)),
        )
        for item in (row.agenda or [])
    ]
    if row.summary:
        session.summary = _summary_from_dict(row.summary)
    for mapping_account, label in (row.speakers or {}).get("mapping", {}).items():
        session.speakers.mapping[mapping_account] = label
    session.speakers.basis.update((row.speakers or {}).get("basis", {}))

    session.documents = [
        ExtractedDocument(
            filename=d.filename, path=d.path, units=[],
            page_count=d.page_count, ocr_pages=list(d.ocr_pages or []),
            chars=d.chars, error=d.error,
        )
        for d in row.documents
    ]
    content = record.content if record else None
    if record:
        session.segments = [TranscriptSegment(**item) for item in content.get("segments", [])]
        session.documents = [
            ExtractedDocument(**{**d, "units": [Passage(**u) for u in d["units"]]})
            for d in content.get("documents", [])
        ]
        session.private_history = content.get("private_history", {})
        session.agenda_status = content.get("agenda_status", "draft")
        session.main_document = content.get("main_document")
        # Records from before drafts existed were all visible meetings.
        session.confirmed = content.get("confirmed", True)
        session.presentation = content.get("presentation", {"filename": None, "page": 1})
        session.highlights = list(content.get("highlights", []))
    else:
        # Upgrade legacy records locally, without downloading models on startup.
        from pathlib import Path

        from ..ingest.extract import extract_document
        for doc in session.documents:
            if Path(doc.path).is_file():
                doc.units = extract_document(doc.path).units
        if row.transcript_text:
            import re
            for i, line in enumerate(row.transcript_text.splitlines()):
                match = re.match(r"\[(\d+):(\d+)\] (.*?): (.*)", line)
                if match:
                    start = int(match[1]) * 60 + int(match[2])
                    session.segments.append(TranscriptSegment(
                        id=f"legacy_{i}", start=start, end=start, text=match[4],
                        speaker=match[3], is_final=True,
                    ))
    # Records saved before document roles existed always had a main document.
    # A stored null is deliberate: every document is supporting.
    legacy = not content or "main_document" not in content
    if legacy and not session.main_document and session.documents:
        session.main_document = session.documents[0].filename
    session._index_ready = False
    return session


def _summary_from_dict(data: dict):  # noqa: ANN001
    from ..types import ActionItem, MeetingSummary

    return MeetingSummary(
        overview_ar=str(data.get("overview_ar") or ""),
        overview_en=str(data.get("overview_en") or ""),
        topics_ar=list(data.get("topics_ar", [])),
        topics_en=list(data.get("topics_en", [])),
        topic_details_ar=list(data.get("topic_details_ar", [])),
        topic_details_en=list(data.get("topic_details_en", [])),
        decisions_ar=list(data.get("decisions_ar", [])),
        decisions_en=list(data.get("decisions_en", [])),
        decision_citations=[list(c) for c in data.get("decision_citations", [])],
        flags=list(data.get("flags", [])),
        actions=[
            ActionItem(
                description_ar=a.get("description_ar", ""),
                description_en=a.get("description_en", ""),
                owner=a.get("owner"), due=a.get("due"),
                due_en=a.get("due_en"), due_ar=a.get("due_ar"),
                citations=list(a.get("citations", [])),
                done=bool(a.get("done", False)),
            )
            for a in data.get("actions", [])
        ],
        approved=bool(data.get("approved")),
        audio_ar=data.get("audio_ar"),
        audio_en=data.get("audio_en"),
    )
