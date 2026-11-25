"""The Arabic pronunciation lexicon applied before omnivoice synthesis."""

from full_sight.config import settings
from full_sight.tts.synth import apply_lexicon, load_lexicon

LEX = {"اتفق": "اتَّفَقَ", "المحدثة": "المُحَدَّثة"}


def test_whole_words_are_diacritised():
    text = "اتفق الفريق على مشاركة الأرقام المحدثة."
    assert apply_lexicon(text, LEX) == "اتَّفَقَ الفريق على مشاركة الأرقام المُحَدَّثة."


def test_waw_and_fa_prefixes_are_kept():
    assert apply_lexicon("واتفق فاتفق", LEX) == "واتَّفَقَ فاتَّفَقَ"


def test_longer_words_are_left_alone():
    # اتفقت / اتفقنا are different words with their own vowels.
    assert apply_lexicon("اتفقت واتفقنا", LEX) == "اتفقت واتفقنا"


def test_already_diacritised_text_is_unchanged():
    assert apply_lexicon("اتَّفَقَ", LEX) == "اتَّفَقَ"


def test_empty_lexicon_is_a_no_op():
    assert apply_lexicon("اتفق", {}) == "اتفق"


def test_shipped_lexicon_parses(tmp_path):
    lex = load_lexicon(settings.tts_arabic_lexicon)
    assert lex["اتفق"] == "اتَّفَقَ"
    assert load_lexicon(tmp_path / "missing.txt") == {}
