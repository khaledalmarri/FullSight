"""Spell out large amounts and percentages in Arabic before speech synthesis.

The local voice model reads "96,500" in Arabic text as two separate numbers
(or digit by digit). Writing the amount as words, in plain MSA without case
endings, is read correctly. Small numbers and dates are left as digits: the
model reads those well, and a spelled-out date would sound stilted.
"""
from __future__ import annotations

import re

_ONES = ["", "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة"]
_TEENS = ["عشرة", "أحد عشر", "اثنا عشر", "ثلاثة عشر", "أربعة عشر", "خمسة عشر",
          "ستة عشر", "سبعة عشر", "ثمانية عشر", "تسعة عشر"]
_TENS = ["", "", "عشرون", "ثلاثون", "أربعون", "خمسون", "ستون", "سبعون", "ثمانون", "تسعون"]
_HUNDREDS = ["", "مائة", "مائتان", "ثلاثمائة", "أربعمائة", "خمسمائة", "ستمائة",
             "سبعمائة", "ثمانمائة", "تسعمائة"]
# (one, two, 3-10 plural, 11+ accusative singular)
_SCALES = [(1_000_000, ("مليون", "مليونان", "ملايين", "مليونًا")),
           (1_000, ("ألف", "ألفان", "آلاف", "ألفًا"))]


def _below_thousand(n: int) -> str:
    parts: list[str] = []
    h, rest = divmod(n, 100)
    if h:
        parts.append(_HUNDREDS[h])
    if 10 <= rest < 20:
        parts.append(_TEENS[rest - 10])
    elif rest:
        tens, ones = divmod(rest, 10)
        if tens and ones:
            parts.append(f"{_ONES[ones]} و{_TENS[tens]}")
        else:
            parts.append(_TENS[tens] or _ONES[ones])
    return " و".join(parts)


def number_to_arabic_words(n: int) -> str:
    if n == 0:
        return "صفر"
    parts: list[str] = []
    for value, (one, two, few, many) in _SCALES:
        count, n = divmod(n, value)
        if not count:
            continue
        if count == 1:
            parts.append(one)
        elif count == 2:
            parts.append(two)
        elif 3 <= count <= 10:
            parts.append(f"{_below_thousand(count)} {few}")
        elif count % 100 in (0, 1, 2):
            parts.append(f"{_below_thousand(count)} {one}")
        else:
            parts.append(f"{_below_thousand(count)} {many}")
    if n:
        parts.append(_below_thousand(n))
    return " و".join(parts)


_GROUPED = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{3})+|\d{5,})(?![\d.,]*\d)")
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*[%٪]")


def spell_numbers_ar(text: str) -> str:
    """Write comma-grouped and five-plus-digit amounts as words; % as بالمئة."""
    text = _GROUPED.sub(lambda m: number_to_arabic_words(int(m.group(1).replace(",", ""))), text)
    return _PERCENT.sub(lambda m: f"{m.group(1)} بالمئة", text)
