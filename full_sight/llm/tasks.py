"""The four LLM-backed jobs: agenda, translation, question answering, summary.

Each returns a typed object with citations attached, and each degrades to an
honest empty/unavailable result rather than raising into the meeting UI.
"""

from __future__ import annotations

import logging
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


def _resolve_citations(ids: list, store: PassageStore | None) -> list[str]:
    """Turn model-emitted ids into human citations, dropping invented ones.

    A hallucinated id is silently discarded rather than shown: a citation the
    reader cannot open is worse than no citation, and the eval counts support.
    """
    out: list[str] = []
    for cid in as_list(ids):
        cid = str(cid).strip().strip("[]")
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
    citations = list(dict.fromkeys(
        evidence_ids[key].citation()
        for cid in as_list(data.get("citations"))
        if (key := str(cid).strip().strip("[]")) in evidence_ids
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


def summarise_meeting(segments: list[TranscriptSegment]) -> MeetingSummary:
    """Draft bilingual topics, decisions and action items for human review."""
    if not segments:
        return MeetingSummary()

    llm = load_llm()
    raw = llm.chat(
        [
            {"role": "system", "content": SUMMARY_SYSTEM},
            {"role": "user", "content": SUMMARY_USER.format(
                transcript=_render_transcript(segments))},
        ],
        max_tokens=2000,
    )
    try:
        data = extract_json(raw)
    except ValueError:
        log.warning("summary: unparseable model output")
        return MeetingSummary()
    if not isinstance(data, dict):
        return MeetingSummary()

    def strings(key: str) -> list[str]:
        return [str(x).strip() for x in as_list(data.get(key)) if str(x).strip()]

    actions: list[ActionItem] = []
    for a in as_list(data.get("actions")):
        if not isinstance(a, dict):
            continue
        desc_ar = str(a.get("description_ar") or "").strip()
        desc_en = str(a.get("description_en") or "").strip()
        if not (desc_ar or desc_en):
            continue
        owner = a.get("owner")
        owner = str(owner).strip() if owner not in (None, "", "null", "unknown") else None
        due = a.get("due")
        actions.append(ActionItem(
            description_ar=desc_ar,
            description_en=desc_en,
            owner=owner,
            due=str(due).strip() if due not in (None, "", "null") else None,
            citations=[str(c) for c in as_list(a.get("citations"))],
        ))

    return MeetingSummary(
        topics_ar=strings("topics_ar"),
        topics_en=strings("topics_en"),
        decisions_ar=strings("decisions_ar"),
        decisions_en=strings("decisions_en"),
        actions=actions,
    )
