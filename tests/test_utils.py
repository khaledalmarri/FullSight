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
