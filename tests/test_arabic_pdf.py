"""Arabic PDF lines come out in reading order, numbers where they were said.

The fixtures were printed from HTML by Chrome, which stores Arabic lines as
visual-order runs and writes lam-alef ligatures back to front: the two faults
plain PyMuPDF extraction passes straight through ("2026 أغسطس31 مارس إلى1").
"""

from pathlib import Path

import pytest

from full_sight.ingest.extract import _line_text, extract_document

FIXTURES = Path(__file__).parent / "fixtures"
EXPECTED = [
    "بلغت الميزانية 14 مليون درهم في عام 2026.",
    "انخفض المؤشر من 8.9% إلى 8.1% (الخيار ب).",
    "المرحلة الأولى على ألا تتجاوز 1,240 مريضا.",
    "يعمل نظام Full Sight منذ 15/10/2026.",
]


@pytest.mark.parametrize("font", ["arial", "geezapro"])
def test_arabic_lines_with_numbers_extract_in_reading_order(font):
    text = extract_document(FIXTURES / f"arabic_numbers_{font}.pdf").units[0].text
    lines = text.splitlines()
    assert lines[:4] == EXPECTED
    # An English sentence quoting an Arabic word keeps its English order.
    assert lines[4].startswith("The committee approved the الميزانية of AED 7.9")


def char(c, x0, width=5.0):
    return {"c": c, "bbox": (x0, 0.0, x0 + width, 10.0)}


def test_visual_runs_are_reordered_by_position():
    # "عام 2026" stored as two runs in visual order: digits first, then Arabic.
    chars = [char(d, 10 + 5 * i) for i, d in enumerate("2026")]
    chars += [char(" ", 32)] + [char(ch, 60 - 6 * i) for i, ch in enumerate("عام")]
    assert _line_text(chars) == "عام 2026"


def test_back_to_front_ligature_is_restored():
    # "لأ" drawn as one glyph, stored as a zero-width alef then lam.
    chars = [char("أ", 20.0, width=0.0), char("ل", 13.0, width=7.0), char("ا", 20.0, width=3.0)]
    assert _line_text(chars) == "الأ"


def test_latin_lines_are_untouched():
    chars = [char(c, 5 * i) for i, c in enumerate("Budget 14.5M")]
    assert _line_text(chars) == "Budget 14.5M"
