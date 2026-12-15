"""The four LLM-backed jobs: agenda, translation, question answering, summary.

Each returns a typed object with citations attached, and each degrades to an
honest empty/unavailable result rather than raising into the meeting UI.
"""

from __future__ import annotations

import logging
import re
from dataclasses import replace

from ..config import settings
from ..retrieval.store import PassageStore
from ..types import (
    ActionItem,
    AgendaItem,
    Answer,
    MeetingSummary,
    Passage,
    RetrievedPassage,
    TranscriptSegment,
    _uid,
)
from ..utils import as_list, detect_language, extract_json, truncate
from .backend import load_llm
from .prompts import (
    AGENDA_REWRITE_USER,
    AGENDA_SYSTEM,
    AGENDA_USER,
    LANGUAGE_NAMES,
    QA_SYSTEM,
    QA_USER,
    SUMMARY_SYSTEM,
    SUMMARY_USER,
    TRANSLATE_SYSTEM,
    TRANSLATE_USER,
)
from .verify import verify_summary

log = logging.getLogger(__name__)

_UNAVAILABLE = {
    "ar": "لا توجد معلومات عن ذلك في المستندات أو في النقاش حتى الآن.",
    "en": "That is not in the uploaded documents or the discussion so far.",
}


def _render_passages(passages: list[Passage], max_chars: int = 900) -> str:
    """Passages as the model sees them: id first, so citing is easy."""
    lines = []
    for p in passages:
        tag = " [OCR]" if p.ocr else ""
        lines.append(
            f"[{p.id}] ({p.source}, {p.locator}){tag}\n{truncate(p.text, max_chars)}"
        )
    return "\n\n".join(lines)


_CITATION_WRAPPER = re.compile(r"^(?:passage|evidence|id|source)?\s*#?\s*", re.I)


def _citation_key(raw) -> str:  # noqa: ANN001
    """A model-emitted citation reduced to the id it names.

    Models copy the template's "<passage id>" literally ("<1>") or decorate the
    id ("[3]", "passage 2", "#4"). Dropping those as unresolvable silently turned
    correct answers into "not available".
    """
    key = str(raw).strip().strip("[]<>()\"' ")
    return _CITATION_WRAPPER.sub("", key).strip()


def _location_key(text: str) -> str:
    """"brief.pdf (p. 4)", "brief.pdf, p. 4" and "brief.pdf p.4" compare equal.

    Some models cite a passage by the source and locator shown in its header
    instead of by its label. That still names exactly one retrieved passage.
    """
    return re.sub(r"[^0-9a-z\u0600-\u06ff]+", "", text.lower())


def _resolve_citations(ids: list, store: PassageStore | None) -> list[str]:
    """Turn model-emitted ids into human citations, dropping invented ones.

    A hallucinated id is silently discarded rather than shown: a citation the
    reader cannot open is worse than no citation, and the eval counts support.
    """
    out: list[str] = []
    for cid in as_list(ids):
        cid = _citation_key(cid)
        if not cid:
            continue
        if store is not None:
            p = store.get(cid)
            if p is None:
                log.debug("dropping unresolvable citation %r", cid)
                continue
            out.append(p.citation())
        else:
            out.append(cid)
    return list(dict.fromkeys(out))


# --------------------------------------------------------------------------- #
# Agenda
# --------------------------------------------------------------------------- #

def _agenda_passages(store: PassageStore, max_passages: int) -> list[Passage]:
    """Passages in document order: with no query yet, position is the better
    prior on what a brief leads with."""
    doc_passages = [p for p in store.passages if p.kind == "document"]
    doc_passages.sort(key=lambda p: (p.source, p.order))
    return doc_passages[:max_passages]


def _parse_agenda(raw: str, store: PassageStore, n_items: int) -> list[AgendaItem]:
    try:
        data = extract_json(raw)
    except ValueError:
        log.warning("agenda: unparseable model output")
        return []
    items = data.get("items", data) if isinstance(data, dict) else data
    out: list[AgendaItem] = []
    seen: set[str] = set()
    for it in as_list(items):
        if not isinstance(it, dict):
            continue
        title_ar = str(it.get("title_ar") or "").strip()
        title_en = str(it.get("title_en") or "").strip()
        key = (title_en or title_ar).lower()
        # The model sometimes restates an item; a repeated topic is dropped.
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(AgendaItem(
            id=_uid("ag"), title_ar=title_ar, title_en=title_en,
            citations=_resolve_citations(it.get("citations"), store),
        ))
    return out[:n_items]


def generate_agenda(
    store: PassageStore,
    n_items: int = 5,
    max_passages: int = 14,
) -> list[AgendaItem]:
    """Draft a bilingual, source-linked agenda of short topic titles."""
    selected = _agenda_passages(store, max_passages)
    if not selected:
        return []
    raw = load_llm().chat(
        [
            {"role": "system", "content": AGENDA_SYSTEM},
            {"role": "user", "content": AGENDA_USER.format(
                passages=_render_passages(selected), n_items=n_items)},
        ],
        max_tokens=800,
    )
    return _parse_agenda(raw, store, n_items)


def rewrite_agenda(
    store: PassageStore,
    current: list[AgendaItem],
    instruction: str,
    n_items: int = 8,
    max_passages: int = 14,
) -> list[AgendaItem]:
    """Rewrite the agenda as the organizer asks, still grounded in the documents."""
    selected = _agenda_passages(store, max_passages)
    agenda = "\n".join(f"- {a.title_en} | {a.title_ar}" for a in current) or "(empty)"
    raw = load_llm().chat(
        [
            {"role": "system", "content": AGENDA_SYSTEM},
            {"role": "user", "content": AGENDA_REWRITE_USER.format(
                passages=_render_passages(selected) if selected else "(none)",
                agenda=agenda, instruction=truncate(instruction.strip(), 500))},
        ],
        max_tokens=800,
    )
    return _parse_agenda(raw, store, n_items)


# --------------------------------------------------------------------------- #
# Translation
# --------------------------------------------------------------------------- #

def translate_text(
    text: str,
    target: str,
    example: tuple[str, str] | None = None,
) -> str:
    """Translate one string into 'ar' (MSA) or 'en'.

    Returns the input unchanged when it is already in the target language, so
    monolingual stretches of a meeting cost nothing.

    `example` is the preceding (source, translation) pair, supplied as a completed
    prior exchange. Given as text inside the request instead, the model translated
    it and prepended the result, so each caption carried the previous one as well.
    As a finished turn it cannot leak: there is nothing left to translate.
    """
    text = text.strip()
    if not text or target not in LANGUAGE_NAMES:
        return text
    if target == "en" and detect_language(text) == target:
        return text

    target_name = LANGUAGE_NAMES[target]
    messages = [{"role": "system", "content": TRANSLATE_SYSTEM}]
    if example and example[0].strip() and example[1].strip():
        messages.append({"role": "user", "content": TRANSLATE_USER.format(
            target_name=target_name, text=truncate(example[0].strip(), 300))})
        messages.append({"role": "assistant", "content": truncate(example[1].strip(), 300)})
    messages.append({"role": "user", "content": TRANSLATE_USER.format(
        target_name=target_name, text=text)})

    llm = load_llm()
    out = llm.chat(
        messages,
        # Translation is bounded by the input; a generous cap still prevents a
        # runaway from stalling the caption stream. Arabic needs more tokens per
        # character than English, hence the ratio rather than a flat number.
        max_tokens=min(settings.llm_max_tokens, max(96, len(text) + 96)),
        temperature=0.1,
    )
    return _clean_translation(out)


def _clean_translation(out: str) -> str:
    """Strip the wrappers small instruction models add around a translation."""
    out = out.strip()
    for prefix in ("Translation:", "الترجمة:", "Text:", "Output:"):
        if out.lower().startswith(prefix.lower()):
            out = out[len(prefix):].strip()
    return out.strip().strip('"').strip("«»").strip()


def translate_segment(
    segment: TranscriptSegment,
    target: str,
    previous: TranscriptSegment | None = None,
) -> str:
    """Translate a segment, caching on the segment so a language switch is free.

    `previous` supplies context only when it already holds a translation in this
    target — no extra model call is made to build one.
    """
    if target == "original":
        return segment.text
    if target in segment.translations:
        return segment.translations[target]

    example = None
    if previous is not None and target in previous.translations:
        example = (previous.text, previous.translations[target])

    translated = translate_text(segment.text, target, example=example)
    segment.translations[target] = translated
    return translated


# --------------------------------------------------------------------------- #
# Question answering
# --------------------------------------------------------------------------- #

def answer_question(
    question: str,
    store: PassageStore,
    top_k: int | None = None,
) -> Answer:
    """Answer from documents plus completed transcript segments, or decline."""
    question = question.strip()
    if not question:
        return Answer(question=question, available=False, text="", language="en")

    lang = detect_language(question)
    reply_lang = "ar" if lang == "ar" else "en"
    hits: list[RetrievedPassage] = store.search(question, top_k=top_k)

    if not hits:
        return Answer(
            question=question,
            available=False,
            text=_UNAVAILABLE[reply_lang],
            language=reply_lang,
        )

    # Short, explicit labels avoid small models truncating compound passage IDs.
    # Only retrieved evidence can resolve a citation; no invented suffix matching.
    evidence_ids = {str(i): hit.passage for i, hit in enumerate(hits, 1)}
    evidence_ids.update({hit.passage.id: hit.passage for hit in hits})
    numbered = [replace(hit.passage, id=str(i)) for i, hit in enumerate(hits, 1)]
    llm = load_llm()
    raw = llm.chat(
        [
            {"role": "system", "content": QA_SYSTEM},
            {"role": "user", "content": QA_USER.format(
                evidence=_render_passages(numbered, max_chars=700),
                question=question)},
        ],
        max_tokens=700,
    )
    try:
        data = extract_json(raw)
    except ValueError:
        # Retrieval found evidence but the model's reply was unusable; say so
        # rather than passing raw output off as a grounded answer.
        log.warning("qa: unparseable model output")
        return Answer(
            question=question, available=False,
            text=("تعذّر إنتاج إجابة موثوقة من الأدلة المتاحة."
                  if reply_lang == "ar"
                  else "Could not produce a reliable answer from the available evidence."),
            supporting=hits, language=reply_lang,
        )

    available = bool(data.get("available", False))
    text = str(data.get("answer") or "").strip()
    by_location = {_location_key(h.passage.citation()): h.passage for h in hits}
    citations = list(dict.fromkeys(
        passage.citation()
        for cid in as_list(data.get("citations"))
        if (passage := evidence_ids.get(_citation_key(cid))
            or by_location.get(_location_key(str(cid)))) is not None
    ))

    # An "available" answer with no resolvable citation is unsupported; the
    # proposal's contract is that answers are evidence-linked (§2).
    if available and not citations:
        available = False
        text = _UNAVAILABLE[reply_lang]

    if not available:
        # A decline with no wording reaches the participant as a blank reply; the
        # model often returns available=false with an empty answer.
        if not text:
            text = _UNAVAILABLE[reply_lang]
        # A citation asserts "this supports my answer". With no answer there is
        # nothing to support, and showing them suggests otherwise. What was
        # retrieved is still on `supporting`, where the UI shows it as evidence.
        citations = []

    return Answer(
        question=question,
        available=available,
        text=text,
        citations=citations,
        supporting=hits,
        language=reply_lang,
    )


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #

def _render_transcript(segments: list[TranscriptSegment], max_chars: int = 14_000) -> str:
    """Transcript for the summariser, timestamped and speaker-tagged.

    When it is too long the middle is dropped, not the end: decisions and
    actions cluster at the close of a meeting.
    """
    lines = [
        f"[{s.timestamp()}] {s.speaker or 'unknown'}: {s.text}"
        for s in segments if s.text.strip()
    ]
    body = "\n".join(lines)
    if len(body) <= max_chars:
        return body
    head = int(max_chars * 0.35)
    tail = max_chars - head
    return body[:head] + "\n[… middle of the meeting omitted for length …]\n" + body[-tail:]


SUMMARY_CHUNK_CHARS = 12_000
"""Transcript characters per summarisation call. Below the old 14k cut-off so
the prompt, transcript and a 2,000-token reply fit Qwen's context together."""


def _transcript_chunks(segments: list[TranscriptSegment], max_chars: int) -> list[list[TranscriptSegment]]:
    """Consecutive runs of segments, each rendering to at most `max_chars`.

    Boundaries fall between segments, so every [mm:ss] mark stays the real one
    and citations from any chunk resolve against the whole transcript.
    """
    chunks: list[list[TranscriptSegment]] = []
    current: list[TranscriptSegment] = []
    size = 0
    for seg in segments:
        if not seg.text.strip():
            continue
        line = len(seg.text) + 24
        if current and size + line > max_chars:
            chunks.append(current)
            current, size = [], 0
        current.append(seg)
        size += line
    if current:
        chunks.append(current)
    return chunks


def _norm_key(text: str) -> str:
    return " ".join(text.lower().split())


def _summarise_chunk(segments: list[TranscriptSegment], part: int, parts: int,
                     reference: str = "") -> dict:
    transcript = _render_transcript(segments, max_chars=SUMMARY_CHUNK_CHARS + 2_000)
    if parts > 1:
        transcript = (f"[Part {part} of {parts} of the meeting. Record only what is "
                      f"in this part.]\n{transcript}")
    messages = [
        {"role": "system", "content": SUMMARY_SYSTEM},
        {"role": "user", "content": SUMMARY_USER.format(
            transcript=transcript, reference=reference or "(none)")},
    ]
    # The quantised model occasionally emits a stray token that breaks the JSON;
    # without a retry the whole part would vanish from the summary with no
    # visible error. Each retry decodes differently (greedy, then warmer), since
    # repeating the same settings can reproduce the same broken output.
    for attempt, temperature in enumerate((None, 0.0, 0.5), 1):
        # Overview and per-topic detail in two languages need more room than
        # the old headings-only reply.
        raw = load_llm().chat(messages, max_tokens=3500, temperature=temperature)
        try:
            data = extract_json(raw)
        except ValueError:
            log.warning("summary: unparseable model output (part %d/%d, attempt %d)", part, parts, attempt)
            continue
        if isinstance(data, dict):
            return data
    return {}


def summarise_meeting(
    segments: list[TranscriptSegment],
    chunk_chars: int = SUMMARY_CHUNK_CHARS,
    reference: str = "",
) -> MeetingSummary:
    """Draft bilingual topics, decisions and action items for human review.

    A long meeting is summarised in consecutive parts and the parts are
    concatenated, not re-summarised: a merge pass would be one more chance to
    drop a citation or alter a figure. Repeated entries are dropped by text.
    """
    if not segments:
        return MeetingSummary()

    chunks = _transcript_chunks(segments, chunk_chars)
    spoken = " ".join(s.text for s in segments)
    summary = MeetingSummary()
    seen: dict[str, set[str]] = {"topic": set(), "decision": set(), "action": set()}

    def strings(data: dict, key: str) -> list[str]:
        return [str(x).strip() for x in as_list(data.get(key)) if str(x).strip()]

    for part, chunk in enumerate(chunks, 1):
        data = _summarise_chunk(chunk, part, len(chunks), reference)
        if not data:
            continue

        overview_en, overview_ar = _bilingual(
            str(data.get("overview_en") or "").strip(), str(data.get("overview_ar") or "").strip())
        if overview_en:
            summary.overview_en = f"{summary.overview_en} {overview_en}".strip()
            summary.overview_ar = f"{summary.overview_ar} {overview_ar}".strip()

        for en, ar, det_en, det_ar in _topics(data, strings):
            key = _norm_key(en or ar)
            if key in seen["topic"]:
                continue
            seen["topic"].add(key)
            en, ar = _bilingual(en, ar)
            det_en, det_ar = _bilingual(det_en, det_ar) if (det_en or det_ar) else ("", "")
            summary.topics_en.append(en)
            summary.topics_ar.append(ar)
            summary.topic_details_en.append(det_en)
            summary.topic_details_ar.append(det_ar)

        for en, ar, cites in _decisions(data):
            en, ar = _bilingual(en, ar)
            key = _norm_key(en or ar)
            if key in seen["decision"]:
                continue
            seen["decision"].add(key)
            summary.decisions_en.append(en)
            summary.decisions_ar.append(ar)
            summary.decision_citations.append(cites)

        for a in as_list(data.get("actions")):
            if not isinstance(a, dict):
                continue
            desc_ar = str(a.get("description_ar") or "").strip()
            desc_en = str(a.get("description_en") or "").strip()
            if not (desc_ar or desc_en):
                continue
            desc_en, desc_ar = _bilingual(desc_en, desc_ar)
            key = _norm_key(desc_en or desc_ar)
            if key in seen["action"]:
                continue
            seen["action"].add(key)
            owner = a.get("owner")
            owner = str(owner).strip() if owner not in (None, "", "null", "unknown") else None

            def due_of(key: str) -> str | None:
                v = a.get(key)
                return _clean_due(str(v), spoken) if v not in (None, "", "null") else None

            due_en, due_ar, due = due_of("due_en"), due_of("due_ar"), due_of("due")
            summary.actions.append(ActionItem(
                description_ar=desc_ar,
                description_en=desc_en,
                owner=owner,
                due=due or due_en or due_ar,
                due_en=due_en or (due if due and detect_language(due) != "ar" else None),
                due_ar=due_ar or (due if due and detect_language(due) == "ar" else None),
                citations=[str(c) for c in as_list(a.get("citations"))],
            ))

    summary.flags = verify_summary(summary, segments)
    return summary


def _topics(data: dict, strings) -> list[tuple[str, str, str, str]]:  # noqa: ANN001
    """Topics as (title_en, title_ar, details_en, details_ar), from the object
    form or the older parallel title lists a model may still fall back to."""
    out: list[tuple[str, str, str, str]] = []
    for t in as_list(data.get("topics")):
        if isinstance(t, dict):
            en = str(t.get("title_en") or "").strip()
            ar = str(t.get("title_ar") or "").strip()
            if en or ar:
                out.append((en, ar, str(t.get("details_en") or "").strip(),
                            str(t.get("details_ar") or "").strip()))
        elif str(t).strip():
            out.append((str(t).strip(), "", "", ""))
    if out:
        return out
    en, ar = strings(data, "topics_en"), strings(data, "topics_ar")
    return [(en[i] if i < len(en) else "", ar[i] if i < len(ar) else "", "", "")
            for i in range(max(len(en), len(ar)))]


def _bilingual(en: str, ar: str) -> tuple[str, str]:
    """Put each text in its language's slot and fill a missing side by translation.

    The model sometimes writes English into the Arabic field and leaves the
    English one empty; shown as is, the item has no text in one language.
    """
    en_lang = detect_language(en) if en else None
    ar_lang = detect_language(ar) if ar else None
    if ar_lang == "en" and en_lang in (None, "ar"):
        en, ar = ar, en
    elif en_lang == "ar" and ar_lang in (None, "en"):
        en, ar = ar, en
    if en and not ar:
        ar = translate_text(en, "ar")
    elif ar and not en:
        en = translate_text(ar, "en")
    return en, ar


_ISO_DATE = re.compile(r"\b((?:19|20)\d{2})-(\d{1,2})-(\d{1,2})\b")
_YEAR = re.compile(r"(?:[\s/.,-]*)\b((?:19|20)\d{2})\b")


def _clean_due(due: str, spoken: str) -> str:
    """Drop a year the model added to a deadline that was said without one.

    Asked for a date, the model fills in a year (often a wrong one) and an ISO
    format. A year is kept only if those digits occur in the transcript.
    """
    due = due.strip()
    iso = _ISO_DATE.search(due)
    if iso and iso.group(1) not in spoken:
        due = due.replace(iso.group(0), f"{int(iso.group(3))}/{int(iso.group(2))}")
    for m in list(_YEAR.finditer(due)):
        if m.group(1) not in spoken:
            due = due.replace(m.group(0), "", 1)
    return due.strip(" ,/-") or due


def _decisions(data: dict) -> list[tuple[str, str, list[str]]]:
    """Decisions as (en, ar, citations), from the cited object form or the
    older parallel string lists a model may still fall back to."""
    out: list[tuple[str, str, list[str]]] = []
    for d in as_list(data.get("decisions")):
        if isinstance(d, dict):
            en = str(d.get("text_en") or "").strip()
            ar = str(d.get("text_ar") or "").strip()
            if en or ar:
                out.append((en, ar, [str(c) for c in as_list(d.get("citations"))]))
    if out:
        return out
    en_list = [str(x).strip() for x in as_list(data.get("decisions_en")) if str(x).strip()]
    ar_list = [str(x).strip() for x in as_list(data.get("decisions_ar")) if str(x).strip()]
    for i in range(max(len(en_list), len(ar_list))):
        out.append((en_list[i] if i < len(en_list) else "",
                    ar_list[i] if i < len(ar_list) else "", []))
    return out
