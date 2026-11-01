"""Meeting vocabulary for Whisper's prompt.

Whisper conditions on "previous text"; filling that slot with the names, bodies
and acronyms a meeting's documents use makes it more likely to spell them the
same way when they are spoken. The slot is small (224 tokens, and Arabic costs
roughly one token per two or three characters), so this ranks and truncates
rather than listing everything.

Sources, in priority order:
  1. an organisation glossary file, one term per line (settings.asr_glossary_path);
  2. the approved agenda titles, in both languages;
  3. terms mined from the documents: Latin-script proper nouns and acronyms, and
     Arabic names introduced by an entity word ("هيئة …", "مشروع …").
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from ..types import AgendaItem, Passage

_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9&]{1,7}\b")
_PROPER = re.compile(r"\b[A-Z][a-z]+(?:[ -](?:of |and |for |the )?[A-Z][a-z]+){0,3}\b")
_AR_ENTITY = re.compile(
    r"(?:هيئة|مشروع|برنامج|منصة|نظام|وزارة|دائرة|مؤسسة|شركة|مبادرة|مركز|مجلس|سياسة|استراتيجية)"
    r"(?:\s+[ء-ي]{2,}){1,2}"
)
_EN_STOP = {
    "The", "This", "That", "These", "Those", "There", "What", "When", "Where", "Which",
    "Who", "How", "And", "But", "For", "With", "From", "Into", "Our", "Your", "Their",
    "Page", "Slide", "Table", "Figure", "Section", "Appendix", "Note", "Yes", "No",
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December", "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday", "In", "On", "At", "To", "Of", "It", "If",
    "We", "As", "By", "An", "A", "Is", "Are", "Be", "All", "Each", "Any", "Not",
}
_ACRONYM_STOP = {"PDF", "PPT", "PPTX", "DOCX", "OK", "AM", "PM", "TBD", "NA", "II", "III", "IV"}


def _clean(term: str) -> str:
    return " ".join(term.split()).strip(" .,:;-–")


def _document_terms(passages: list[Passage]) -> list[str]:
    counts: Counter[str] = Counter()
    for p in passages:
        text = p.text
        for m in _ACRONYM.findall(text):
            if m not in _ACRONYM_STOP:
                counts[m] += 1
        for m in _PROPER.findall(text):
            words = m.split()
            # A lone capitalised word is usually a sentence start; keep it only if
            # it recurs (counted below) and is not a function word.
            if len(words) == 1 and m in _EN_STOP:
                continue
            if words[0] in _EN_STOP:
                m = " ".join(words[1:])
                if not m:
                    continue
            counts[_clean(m)] += 2 if len(words) > 1 else 1
        for m in _AR_ENTITY.findall(text):
            counts[_clean(m)] += 2
    # Single words must recur to count; multi-word names and acronyms need not.
    ranked = [t for t, c in counts.most_common() if c >= 2 or " " in t or t.isupper()]
    return ranked


def read_glossary(path: str | Path | None) -> list[str]:
    if not path:
        return []
    path = Path(path)
    if not path.exists():
        return []
    return [_clean(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def meeting_terms(
    passages: list[Passage],
    agenda: list[AgendaItem] | None = None,
    glossary: list[str] | None = None,
    max_chars: int = 160,
) -> str | None:
    """A comma-separated vocabulary line within `max_chars`, or None if empty."""
    candidates: list[str] = list(glossary or [])
    for item in agenda or []:
        candidates += [item.title_en, item.title_ar]
    candidates += _document_terms([p for p in passages if p.kind == "document"])

    out: list[str] = []
    seen: set[str] = set()
    size = 0
    for term in candidates:
        term = _clean(term)
        key = term.lower()
        if not term or key in seen or len(term) > 40:
            continue
        if size + len(term) + 2 > max_chars:
            continue
        seen.add(key)
        out.append(term)
        size += len(term) + 2
    return ", ".join(out) or None
