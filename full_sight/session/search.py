"""Search across every meeting a user can open.

Each meeting already has its own passage store for in-meeting questions, but
that store only exists while the meeting is loaded and covers one meeting. Here
the question is "where did we talk about X?", across the whole catalogue, and
the answer is a list of places to go: a transcript line, a decision, an action,
an agenda item, a page of a document.

Ranking is the same hybrid as in-meeting retrieval: multilingual-e5 for
paraphrase and cross-language matches, BM25 for exact strings (codes, amounts,
names), fused by reciprocal rank. Embeddings are cached per meeting and only
recomputed when that meeting's searchable text changes, so a search is one
query encoding plus a matrix product.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from dataclasses import dataclass

import numpy as np

from ..config import settings
from ..retrieval.chunking import chunk_units
from ..retrieval.keyword import KeywordIndex
from ..retrieval.store import RRF_K, PassageStore

log = logging.getLogger(__name__)

_PAGE = re.compile(r"(?:p\.|slide)\s*(\d+)")

DENSE_FLOOR = 0.82
"""multilingual-e5 compresses cosine into a narrow band: on this project's
meetings, unrelated queries ("zebra quantum spaceship") top out near 0.80 while
real matches sit at 0.83-0.86. The in-meeting floor (settings.retrieval_min_score)
is tuned for answer gating together with an LLM, not for a result list a person
reads, so search uses its own."""

DENSE_MIN_CHARS = 40
"""Below this, a passage may only enter through the keyword side. Short
dialect lines ("بايين بيزيد وايد") embed near the centre of the Arabic space
and score 0.84-0.86 against almost any Arabic query, outranking real matches."""

KEYWORD_MIN_COVERAGE = 0.5
"""A keyword-only hit must contain at least half the query's IDF mass, so one
shared common word does not surface a passage."""


@dataclass
class Entry:
    meeting_id: str
    kind: str  # transcript | document | decision | action | topic | agenda
    text: str
    locator: str = ""
    start: float | None = None
    page: int | None = None
    source: str | None = None


def _entries(session) -> list[Entry]:  # noqa: ANN001  (MeetingSession)
    out: list[Entry] = []
    sid = session.id
    for seg in list(session.segments):
        text = " ".join(dict.fromkeys([seg.text, *seg.translations.values()]))
        if len(seg.text.strip()) >= 12:
            out.append(Entry(sid, "transcript", text, seg.timestamp(), start=seg.start))
    for item in session.agenda:
        text = " · ".join(t for t in (item.title_en, item.title_ar, item.detail_en, item.detail_ar) if t)
        if text:
            out.append(Entry(sid, "agenda", text))
    summary = session.summary
    if summary is not None:
        for i in range(max(len(summary.decisions_en), len(summary.decisions_ar))):
            parts = [x[i] for x in (summary.decisions_en, summary.decisions_ar) if i < len(x) and x[i]]
            if parts:
                cites = summary.decision_citations[i] if i < len(summary.decision_citations) else []
                out.append(Entry(sid, "decision", " · ".join(parts), cites[0] if cites else ""))
        for i in range(max(len(summary.topics_en), len(summary.topics_ar))):
            parts = [x[i] for x in (summary.topics_en, summary.topics_ar) if i < len(x) and x[i]]
            if parts:
                out.append(Entry(sid, "topic", " · ".join(parts)))
        for a in summary.actions:
            text = " · ".join(t for t in (a.description_en, a.description_ar, a.owner or "") if t)
            if text:
                out.append(Entry(sid, "action", text, a.citations[0] if a.citations else ""))
    for doc in session.documents:
        if not doc.units:
            continue
        for chunk in chunk_units(doc.units):
            # Only pages and slides map to something the room can open.
            match = _PAGE.search(chunk.locator or "")
            page = int(match[1]) if match else None
            out.append(Entry(sid, "document", chunk.text, chunk.locator, page=page, source=doc.filename))
    return out


class MeetingSearch:
    def __init__(self) -> None:
        self._cache: dict[str, tuple[str, list[Entry], np.ndarray | None]] = {}
        self._lock = threading.Lock()
        self._encoder = PassageStore()

    def _encode(self, texts: list[str]) -> np.ndarray | None:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        try:
            return self._encoder._encode(texts)
        except Exception:
            # No embedding model available (offline first run, broken install):
            # keyword search still works, so degrade instead of failing.
            log.warning("embedding unavailable; meeting search falls back to keywords", exc_info=True)
            return None

    def _indexed(self, session) -> tuple[list[Entry], np.ndarray | None]:  # noqa: ANN001
        entries = _entries(session)
        digest = hashlib.sha1("\x1f".join(f"{e.kind}:{e.text}" for e in entries).encode()).hexdigest()
        with self._lock:
            cached = self._cache.get(session.id)
        if cached and cached[0] == digest:
            return cached[1], cached[2]
        matrix = self._encode([PassageStore._doc_text(_as_passage(e)) for e in entries])
        with self._lock:
            self._cache[session.id] = (digest, entries, matrix)
        return entries, matrix

    def search(self, sessions: list, query: str, limit: int = 30) -> list[dict]:
        query = query.strip()
        if not query:
            return []
        entries: list[Entry] = []
        blocks: list[np.ndarray] = []
        dense_ok = True
        for session in sessions:
            got, matrix = self._indexed(session)
            entries.extend(got)
            if matrix is None:
                dense_ok = False
            elif got:
                blocks.append(matrix)
        if not entries:
            return []

        fused: dict[int, float] = {}
        cosine = np.zeros(len(entries), dtype=np.float32)
        if dense_ok and blocks:
            qv = self._encode([PassageStore._query_text(query)])
            if qv is not None:
                cosine = np.vstack(blocks) @ qv[0]
                floor = max(settings.retrieval_min_score, DENSE_FLOOR)
                admitted = (i for i in np.argsort(-cosine)
                            if cosine[i] >= floor and len(entries[i].text) >= DENSE_MIN_CHARS)
                for rank, i in enumerate(admitted):
                    fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + rank + 1)

        keywords = KeywordIndex([e.text for e in entries])
        bm25 = keywords.scores(query)
        ranked = sorted(range(len(entries)), key=lambda i: -bm25[i])
        rank = 0
        for i in ranked:
            if bm25[i] <= 0:
                break
            if keywords.coverage(query, i) < KEYWORD_MIN_COVERAGE:
                continue
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
            rank += 1

        titles = {s.id: s for s in sessions}
        results = []
        seen: set[tuple[str, str, str]] = set()
        for i in sorted(fused, key=lambda i: -fused[i]):
            if len(results) >= limit:
                break
            e = entries[i]
            # Decks often repeat a slide's text (handouts, appendix copies).
            key = (e.meeting_id, e.kind, e.text)
            if key in seen:
                continue
            seen.add(key)
            session = titles[e.meeting_id]
            text = e.text if len(e.text) <= 320 else e.text[:317].rstrip() + "…"
            results.append({
                "meeting_id": e.meeting_id,
                "meeting_title": session.title,
                "meeting_start": session.scheduled_start or session.created_at,
                "kind": e.kind,
                "text": text,
                "locator": e.locator,
                "start": e.start,
                "page": e.page,
                "source": e.source,
                "score": round(float(fused[i]), 5),
                "similarity": round(float(cosine[i]), 3),
            })
        return results


def _as_passage(e: Entry):  # noqa: ANN202
    from ..types import Passage

    return Passage(id="", text=e.text, source=e.source or "", locator=e.locator)


searcher = MeetingSearch()
