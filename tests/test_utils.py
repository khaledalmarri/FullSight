"""Language detection, Arabic normalisation, and LLM output parsing."""

import pytest

from full_sight.utils import detect_language, extract_json, normalise_arabic, truncate


class TestDetectLanguage:
    def test_english(self):
        assert detect_language("The budget was approved today.") == "en"

    def test_arabic(self):
        assert detect_language("تم اعتماد الميزانية اليوم") == "ar"

    def test_code_switched(self):
        assert detect_language("نحتاج إلى data engineers للمشروع") == "mixed"

    def test_no_letters(self):
        assert detect_language("123 ... !!") == "unknown"

    def test_inserted_arabic_word_counts_as_code_switching(self):
        # Insertional code-switching is what it is; downstream this means the
        # segment gets translated rather than passed through.
        assert detect_language("Please review the ميزانية document") == "mixed"

    def test_long_english_sentence_is_not_flipped_by_one_borrowed_word(self):
        text = ("Please review the attached ميزانية document before tomorrow "
                "morning and send your written comments to the programme office")
        assert detect_language(text) == "en"


class TestNormaliseArabic:
    def test_folds_alef_variants(self):
        assert normalise_arabic("أحمد") == normalise_arabic("احمد")

    def test_strips_diacritics(self):
        assert normalise_arabic("مُحَمَّد") == normalise_arabic("محمد")

    def test_folds_ta_marbuta_and_ya(self):
        assert normalise_arabic("المنصة") == normalise_arabic("المنصه")
        assert normalise_arabic("على") == normalise_arabic("علي")

    def test_removes_tatweel(self):
        assert normalise_arabic("مـــرحبا") == "مرحبا"


class TestExtractJson:
    def test_plain(self):
        assert extract_json('{"a": 1}') == {"a": 1}

    def test_fenced(self):
        assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}

    def test_with_prose_around_it(self):
        raw = 'Here is the agenda:\n{"items": [{"title_en": "Budget"}]}\nHope that helps.'
        assert extract_json(raw)["items"][0]["title_en"] == "Budget"

    def test_strips_thinking_block(self):
        raw = '<think>let me consider</think>{"available": false}'
        assert extract_json(raw) == {"available": False}

    def test_brace_inside_string_does_not_break_balance(self):
        raw = 'text {"answer": "use {curly} braces", "ok": true} tail'
        assert extract_json(raw)["answer"] == "use {curly} braces"

    def test_array(self):
        assert extract_json("noise [1, 2, 3] noise") == [1, 2, 3]

    def test_raises_when_absent(self):
        with pytest.raises(ValueError):
            extract_json("no json at all here")

    def test_raises_on_empty(self):
        with pytest.raises(ValueError):
            extract_json("")


def test_truncate_keeps_short_text():
    assert truncate("short", 20) == "short"


def test_truncate_marks_cut_text():
    out = truncate("a" * 100, 20)
    assert len(out) <= 20 and out.endswith("…")


# Gemma 4 (4-bit MLX) emits a stray bare word at the end of a list; seen on
# real meetings, where it emptied the whole summary.
_STRAY_REPLIES = [
    '```json\n{\n  "topics": [\n    "a",\n    "b",\n enough\n  ],\n  "n": 1\n}\n```',
    '{\n  "topics": [\n    "a",\n enough",\n    "b"\n  ]\n}',
]


@pytest.mark.parametrize("raw", _STRAY_REPLIES)
def test_extract_json_repairs_a_stray_bare_word(raw):
    data = extract_json(raw)
    assert data["topics"] in (["a", "b"],)


def test_extract_json_repair_keeps_json_literals():
    raw = '{\n  "x": [\n    null,\n    true,\n    false,\n oops\n  ]\n}'
    assert extract_json(raw) == {"x": [None, True, False]}


def test_extract_json_leaves_valid_json_untouched():
    raw = '{"word": "enough", "list": ["enough"]}'
    assert extract_json(raw) == {"word": "enough", "list": ["enough"]}


def test_extract_json_repairs_junk_before_the_indent():
    raw = '{\n  "t": [\n    "a",\ns    "b"\n  ],\n  "n": 1\n}'
    assert extract_json(raw) == {"t": ["a", "b"], "n": 1}


def test_extract_json_repairs_a_word_in_place_of_the_opening_quote():
    raw = '{\n  "t": [\n    "a",\nيكتشف التوسع في السوق"\n  ],\n  "n": 1\n}'
    assert extract_json(raw) == {"t": ["a", "يكتشف التوسع في السوق"], "n": 1}


def test_broken_object_is_not_replaced_by_its_inner_list():
    # Unrepairable object: an inner list alone would silently empty a summary,
    # but it is still returned when nothing better can be recovered.
    raw = '{"topics": ["a", "b"], "actions": [{"x": 1 2}]}'
    assert extract_json(raw) == ["a", "b"]
    repairable = '{\n  "topics": [\n    "a",\n enough\n  ],\n  "actions": []\n}'
    assert extract_json(repairable) == {"topics": ["a"], "actions": []}


def test_a_top_level_list_is_still_returned():
    assert extract_json('Here: ["a", "b"]') == ["a", "b"]
