"""Error rates, variety bucketing, speaker assignment, grounding."""

from full_sight.eval.metrics import (
    cer,
    citation_support,
    classify_variety,
    diarization_error,
    extraction_accuracy,
    wer,
    wer_by_variety,
)
from full_sight.types import Answer, TranscriptSegment


class TestWer:
    def test_perfect(self):
        assert wer("the budget was approved", "the budget was approved").rate == 0.0

    def test_counts_substitution(self):
        er = wer("the budget was approved", "the budget was rejected")
        assert (er.substitutions, er.deletions, er.insertions) == (1, 0, 0)
        assert er.rate == 0.25

    def test_counts_deletion_and_insertion(self):
        assert wer("a b c", "a c").deletions == 1
        assert wer("a c", "a b c").insertions == 1

    def test_punctuation_and_case_ignored(self):
        assert wer("The Budget, approved!", "the budget approved").rate == 0.0

    def test_arabic_punctuation_ignored(self):
        assert wer("نعم، تمت الموافقة؛ متى؟", "نعم تمت الموافقة متى").rate == 0.0
        assert cer("فلانة، وفلان", "فلانه وفلان") == 0.0

    def test_arabic_orthography_folded(self):
        # Same words, different alef and ta-marbuta conventions: not an error.
        assert wer("أحمد راجع المنصة", "احمد راجع المنصه").rate == 0.0

    def test_empty_reference_with_output_is_fully_wrong(self):
        assert wer("", "spurious words").rate == 1.0

    def test_empty_both(self):
        assert wer("", "").rate == 0.0


def test_cer_is_gentler_than_wer_on_one_affix():
    ref, hyp = "المنصات الرقمية", "المنصة الرقمية"
    assert cer(ref, hyp) < wer(ref, hyp).rate


class TestClassifyVariety:
    def test_declared_wins_over_script(self):
        assert classify_variety("كلام إماراتي", "emirati") == "emirati"

    def test_declared_alias(self):
        assert classify_variety("text", "gulf") == "emirati"

    def test_falls_back_to_script(self):
        assert classify_variety("purely english text here") == "english"
        assert classify_variety("نص عربي فقط") == "msa"

    def test_detects_code_switching(self):
        assert classify_variety("نحتاج data engineers الآن") == "code_switched"


def test_wer_by_variety_aggregates_by_corpus_not_by_utterance():
    pairs = [
        ("one two three four", "one two three four", "english"),   # 0/4
        ("خمسة ستة", "خمسة سبعة", "emirati"),                      # 1/2
    ]
    r = wer_by_variety(pairs).to_dict()
    assert r["by_variety"]["english"]["wer"] == 0.0
    assert r["by_variety"]["emirati"]["wer"] == 0.5
    # 1 error over 6 reference words, not the mean of 0.0 and 0.5.
    assert r["overall"]["wer"] == round(1 / 6, 4)
    assert r["by_variety"]["emirati"]["n_utterances"] == 1


class TestDiarizationError:
    def _segments(self):
        return [
            TranscriptSegment(id="a", start=0, end=2, text="x", speaker="SPEAKER_00"),
            TranscriptSegment(id="b", start=2, end=4, text="y", speaker="SPEAKER_00"),
            TranscriptSegment(id="c", start=4, end=6, text="z", speaker="SPEAKER_01"),
        ]

    def test_arbitrary_labels_are_mapped_before_scoring(self):
        ref = {"a": "S1", "b": "S1", "c": "S2"}
        out = diarization_error(self._segments(), ref)
        assert out["accuracy"] == 1.0
        assert out["label_map"] == {"SPEAKER_00": "S1", "SPEAKER_01": "S2"}

    def test_unassigned_counted_apart_from_wrong(self):
        segs = self._segments()
        segs[2].speaker = None
        out = diarization_error(segs, {"a": "S1", "b": "S1", "c": "S2"})
        assert out["unassigned"] == 1
        assert out["wrong"] == 0
        assert out["confusion_rate"] == 0.0
        assert out["error_rate"] > 0

    def test_no_reference(self):
        assert diarization_error(self._segments(), {}) == {"n": 0}


class TestCitationSupport:
    def test_uncited_available_answer_is_flagged(self):
        answers = [
            Answer("q1", True, "supported", citations=["brief.pdf (p. 1)"]),
            Answer("q2", True, "unsupported", citations=[]),
            Answer("q3", False, "not in the documents"),
        ]
        out = citation_support(answers)
        assert out["unsupported_claims"] == 1
        assert out["citation_rate"] == 0.5
        assert out["decline_rate"] == round(1 / 3, 4)

    def test_precision_and_recall_against_gold(self):
        answers = [Answer("q", True, "a", citations=["A", "B"])]
        out = citation_support(answers, gold={"q": ["A", "C"]})
        assert out["citation_precision"] == 0.5
        assert out["citation_recall"] == 0.5

    def test_empty(self):
        assert citation_support([]) == {"n": 0}


def test_extraction_accuracy_reports_coverage_alongside_cer():
    ref = "the platform integration is complete and the gateway is outstanding"
    out = extraction_accuracy(extracted=ref[:30], reference=ref)
    assert out["coverage"] < 0.6          # truncation is visible
    assert out["cer"] > 0.0
