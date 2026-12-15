"""Checks a drafted summary against the transcript it claims to rest on.

The model is not trusted with numbers: Qwen3-4B was observed turning "14
million" into "4 million" and "26.5" into "6.5" under deterministic decoding
(planner §14). Nothing here rewrites the summary. It produces *flags* the
organizer sees before approving, because a silent auto-correction would be one
more unverified model of what was said.

Two checks:
  * citations — every "mm:ss" must point at a real transcript segment; near
    misses snap to the segment, invented ones are dropped.
  * numbers — every number in a decision or action must appear in the speech it
    cites (or, if it cites nothing, anywhere in the transcript), and the Arabic
    and English versions of one item must carry the same numbers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..types import MeetingSummary, TranscriptSegment

_TIMESTAMP = re.compile(r"^\s*(\d{1,3}):(\d{2})(?::(\d{2}))?\s*$")
CITATION_TOLERANCE_S = 5.0
"""A model citing 12:04 for a segment starting 12:03 is pointing at it."""

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_NUMBER = re.compile(r"\d+(?:[.,٫]\d+)*")

_SCALES = {
    "thousand": 1e3, "thousands": 1e3, "ألف": 1e3, "الف": 1e3, "آلاف": 1e3, "الاف": 1e3, "k": 1e3,
    "million": 1e6, "millions": 1e6, "مليون": 1e6, "ملايين": 1e6, "m": 1e6, "mn": 1e6,
    "billion": 1e9, "billions": 1e9, "مليار": 1e9, "مليارات": 1e9, "bn": 1e9,
}

# Spoken numbers. Whisper writes Arabic numbers as words more often than digits,
# so a summary "14" must be able to match a transcript "أربعة عشر".
_UNITS_EN = {w: i for i, w in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"])}
_TENS_EN = {w: (i + 2) * 10 for i, w in enumerate(
    ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"])}
_UNITS_AR = {
    "صفر": 0, "واحد": 1, "واحده": 1, "اثنين": 2, "اثنان": 2, "اتنين": 2, "ثلاث": 3, "ثلاثه": 3,
    "ثلاثة": 3, "اربع": 4, "اربعه": 4, "أربع": 4, "أربعة": 4, "اربعة": 4, "خمس": 5, "خمسه": 5,
    "خمسة": 5, "ست": 6, "سته": 6, "ستة": 6, "سبع": 7, "سبعه": 7, "سبعة": 7, "ثمان": 8,
    "ثمانيه": 8, "ثمانية": 8, "ثماني": 8, "تسع": 9, "تسعه": 9, "تسعة": 9, "عشر": 10,
    "عشره": 10, "عشرة": 10,
}
_TENS_AR = {
    "عشرين": 20, "عشرون": 20, "ثلاثين": 30, "ثلاثون": 30, "اربعين": 40, "أربعين": 40,
    "أربعون": 40, "خمسين": 50, "خمسون": 50, "ستين": 60, "ستون": 60, "سبعين": 70, "سبعون": 70,
    "ثمانين": 80, "ثمانون": 80, "تسعين": 90, "تسعون": 90,
}
_HUNDRED = {"hundred": 100, "مية": 100, "مئة": 100, "مائة": 100, "ميه": 100}
_ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
    "eighth": 8, "ninth": 9, "tenth": 10,
    "اول": 1, "أول": 1, "اولى": 1, "أولى": 1, "ثاني": 2, "ثانية": 2, "ثانيه": 2, "ثالث": 3,
    "ثالثة": 3, "ثالثه": 3, "رابع": 4, "رابعة": 4, "رابعه": 4, "خامس": 5, "خامسة": 5, "خامسه": 5,
    "سادس": 6, "سادسة": 6, "سادسه": 6, "سابع": 7, "سابعة": 7, "سابعه": 7, "ثامن": 8, "ثامنة": 8,
    "ثامنه": 8, "تاسع": 9, "تاسعة": 9, "تاسعه": 9, "عاشر": 10, "عاشرة": 10, "عاشره": 10,
}
"""Ordinals count as numbers only in speech: "المرحلة الثانية" supports a summary's
"Phase 2", but a summary's "second" is too often not a figure to be checked."""
_TIMESTAMP_INLINE = re.compile(r"[\[(]\s*\d{1,2}:\d{2}(?::\d{2})?(?:\s*[,،]\s*\d{1,2}:\d{2}(?::\d{2})?)*\s*[\])]")
_WORD = re.compile(r"[A-Za-z]+|[؀-ۿ]+|\d+(?:[.,٫]\d+)*")


def _strip_prefix(token: str) -> str:
    """Arabic conjunction/article prefixes: "وأربعة", "بالمليون"."""
    for prefix in ("وال", "بال", "و", "ب", "ال"):
        if token.startswith(prefix) and len(token) - len(prefix) >= 3:
            rest = token[len(prefix):]
            if rest in _UNITS_AR or rest in _TENS_AR or rest in _SCALES or rest in _HUNDRED or rest in _ORDINALS:
                return rest
    return token


def _compound_hundreds(token: str) -> float | None:
    """"خمسمية", "ثلاثمائة": Arabic writes 300–900 as one word."""
    for suffix in ("مية", "مئة", "مائة", "ميه"):
        if token.endswith(suffix) and token != suffix:
            unit = _UNITS_AR.get(token[: -len(suffix)])
            if unit:
                return float(unit * 100)
    return None


def _to_float(raw: str) -> float | None:
    raw = raw.translate(_DIGITS).replace("٫", ".")
    # "14,000,000" is a thousands separator; "26,5" a European decimal.
    if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", raw):
        raw = raw.replace(",", "")
    else:
        raw = raw.replace(",", ".")
    try:
        return float(raw)
    except ValueError:
        return None


_AMBIGUOUS = {"one", "واحد", "واحده"}
"""Number words that are usually not numbers in a written sentence ("no one
objected"). Read in speech, where they might be; skipped in summary text."""


def numbers_in(text: str, strict: bool = False) -> set[float]:
    """Every numeric value a text states, written as digits or as words.

    A scaled amount contributes both readings ("14 million" → 14 and 14e6), so a
    transcript saying "fourteen million" and a summary saying "14,000,000" agree.
    `strict` skips ambiguous number words; use it for the text being checked.
    """
    # A timestamp is a citation, not a figure the text asserts.
    text = _TIMESTAMP_INLINE.sub(" ", text)
    tokens = [_strip_prefix(t) for t in _WORD.findall(text.translate(_DIGITS).lower())]
    if strict:
        tokens = [t for t in tokens if t not in _AMBIGUOUS]
    else:
        # Read an ordinal as its cardinal word, so "الخامس عشر" combines to 15
        # exactly as "خمسة عشر" does.
        cardinal = {v: k for k, v in _UNITS_EN.items()}
        tokens = [cardinal[_ORDINALS[t]] if t in _ORDINALS else t for t in tokens]
    values: set[float] = set()
    pending: float | None = None   # a number awaiting a possible scale word
    words_value: float | None = None

    def flush() -> None:
        nonlocal pending, words_value
        if words_value is not None:
            pending = words_value if pending is None else pending
        if pending is not None:
            values.add(pending)
        pending = words_value = None

    for tok in tokens:
        hundreds = _compound_hundreds(tok)
        if hundreds is not None:
            if words_value is not None and words_value >= 1000:
                words_value += hundreds
            else:
                flush()
                words_value = hundreds
        elif tok[0].isdigit():
            flush()
            pending = _to_float(tok)
        elif tok in _UNITS_EN or tok in _UNITS_AR:
            unit = _UNITS_EN.get(tok, _UNITS_AR.get(tok, 0))
            if pending is not None and words_value is None:
                flush()
            # "أربعة عشر" = 4 then 10 → 14; "twenty four" = 20 then 4 → 24.
            if words_value is not None and unit == 10 and words_value < 10:
                words_value += 10
            elif words_value is not None and words_value % 10 == 0 and words_value >= 20 and unit < 10 or words_value is not None and words_value % 100 == 0 and words_value >= 100:
                words_value += unit
            else:
                flush()
                words_value = float(unit)
        elif tok in _TENS_EN or tok in _TENS_AR:
            tens = _TENS_EN.get(tok, _TENS_AR.get(tok, 0))
            if words_value is not None and words_value < 10:
                words_value += tens   # Arabic order: "أربعة وعشرين" = 24
            elif words_value is not None and words_value % 100 == 0 and words_value >= 100:
                words_value += tens
            else:
                flush()
                words_value = float(tens)
        elif tok in _HUNDRED:
            words_value = (words_value or 1) * 100
        elif tok in _SCALES:
            base = words_value if words_value is not None else pending
            if base is not None:
                values.add(base)
                values.add(base * _SCALES[tok])
                pending = words_value = None
            elif tok not in ("k", "m", "mn", "bn"):
                values.add(_SCALES[tok])   # a bare "million" means one million
        elif tok in ("and",) and words_value is not None:
            continue
        else:
            flush()
    flush()
    return values


def _value_matches(value: float, pool: set[float]) -> bool:
    return any(abs(value - p) <= 1e-6 * max(1.0, abs(p)) for p in pool)


def _parse_timestamp(value: str) -> float | None:
    m = _TIMESTAMP.match(str(value))
    if not m:
        return None
    a, b, c = m.groups()
    if c is not None:
        return int(a) * 3600 + int(b) * 60 + int(c)
    return int(a) * 60 + int(b)


@dataclass
class _Index:
    segments: list[TranscriptSegment]

    def resolve(self, citation: str) -> TranscriptSegment | None:
        t = _parse_timestamp(citation)
        if t is None or not self.segments:
            return None
        best = min(self.segments, key=lambda s: abs(s.start - t))
        if abs(best.start - t) <= CITATION_TOLERANCE_S or best.start <= t <= best.end:
            return best
        return None


def resolve_citations(citations: list[str], segments: list[TranscriptSegment]) -> tuple[list[str], list[str]]:
    """Snap citations onto real segment timestamps. Returns (kept, dropped)."""
    index = _Index(segments)
    kept: list[str] = []
    dropped: list[str] = []
    for c in citations:
        seg = index.resolve(c)
        if seg is None:
            dropped.append(str(c))
        else:
            kept.append(seg.timestamp())
    return list(dict.fromkeys(kept)), dropped


def _cited_text(citations: list[str], segments: list[TranscriptSegment]) -> str:
    """The cited segment plus its neighbours: a number is often said in the
    sentence before the one the model points at."""
    index = _Index(segments)
    picked: set[int] = set()
    for c in citations:
        seg = index.resolve(c)
        if seg is None:
            continue
        i = segments.index(seg)
        picked.update(range(max(0, i - 1), min(len(segments), i + 2)))
    return " ".join(segments[i].text for i in sorted(picked))


def _format(v: float) -> str:
    return f"{int(v):,}" if v == int(v) else f"{v:g}"


def _check_item(
    kind: str, index: int, text_ar: str, text_en: str, citations: list[str],
    segments: list[TranscriptSegment], full_values: set[float],
) -> list[dict]:
    flags: list[dict] = []
    if citations:
        pool, scope = numbers_in(_cited_text(citations, segments)), "cited"
    else:
        pool, scope = full_values, "transcript"

    for lang, text in (("en", text_en), ("ar", text_ar)):
        values = numbers_in(text, strict=True)
        # "4 million" against a transcript "4,000,000": either reading of a
        # scaled amount counts as support.
        unsupported = sorted(
            v for v in values
            if not _value_matches(v, pool)
            and not any(_value_matches(v * s, pool) or _value_matches(v / s, pool)
                        for s in (1e3, 1e6, 1e9)))
        # Show "4,000,000", not also its unscaled reading "4".
        unsupported = [v for v in unsupported
                       if not any(_value_matches(v * s, set(unsupported)) for s in (1e3, 1e6, 1e9))]
        if unsupported:
            if scope == "cited" and all(_value_matches(v, full_values) for v in unsupported):
                detail = "said in the meeting, but not at the cited time"
                code = "number_not_at_citation"
            else:
                detail = "not found in what was said"
                code = "number_not_in_transcript"
            flags.append({
                "item": kind, "index": index, "language": lang, "code": code,
                "values": [_format(v) for v in unsupported], "detail": detail,
            })

    en_vals, ar_vals = numbers_in(text_en, strict=True), numbers_in(text_ar, strict=True)
    if en_vals and ar_vals:
        # Compare the leading figure of each scaled pair, not every reading.
        only_en = {v for v in en_vals if not _value_matches(v, ar_vals)}
        only_ar = {v for v in ar_vals if not _value_matches(v, en_vals)}
        if only_en and only_ar:
            flags.append({
                "item": kind, "index": index, "language": "both", "code": "language_mismatch",
                "values": [_format(v) for v in sorted(only_en | only_ar)],
                "detail": "the Arabic and English versions state different numbers",
            })
    return flags


def verify_summary(summary: MeetingSummary, segments: list[TranscriptSegment]) -> list[dict]:
    """Snap citations in place and return the flags the reviewer should see.

    Only decisions and actions are checked: they are what people act on, and
    topics are headings that rarely carry figures.
    """
    segments = sorted((s for s in segments if s.text.strip()), key=lambda s: s.start)
    full_values = numbers_in(" ".join(s.text for s in segments))
    flags: list[dict] = []

    n = max(len(summary.decisions_en), len(summary.decisions_ar))
    while len(summary.decision_citations) < n:
        summary.decision_citations.append([])
    for i in range(n):
        kept, dropped = resolve_citations(summary.decision_citations[i], segments)
        summary.decision_citations[i] = kept
        if dropped:
            flags.append({"item": "decision", "index": i, "language": "both",
                          "code": "citation_not_found", "values": dropped,
                          "detail": "cited time does not match any transcript segment"})
        en = summary.decisions_en[i] if i < len(summary.decisions_en) else ""
        ar = summary.decisions_ar[i] if i < len(summary.decisions_ar) else ""
        flags += _check_item("decision", i, ar, en, kept, segments, full_values)

    for i, action in enumerate(summary.actions):
        kept, dropped = resolve_citations(action.citations, segments)
        action.citations = kept
        if dropped:
            flags.append({"item": "action", "index": i, "language": "both",
                          "code": "citation_not_found", "values": dropped,
                          "detail": "cited time does not match any transcript segment"})
        en = " ".join(filter(None, [action.description_en, action.due_en or action.due]))
        ar = " ".join(filter(None, [action.description_ar, action.due_ar or action.due]))
        flags += _check_item("action", i, ar, en, kept, segments, full_values)
    return flags
