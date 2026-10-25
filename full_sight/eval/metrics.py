"""Metrics for the evaluation in proposal §4.

The measurements the proposal asks for, and where each lives:

  word error rate, separately for Emirati / MSA / English / code-switched
      -> wer(), wer_by_variety()
  speaker assignment errors
      -> diarization_error()
  time from utterance completion to a stable caption
      -> StreamingTranscriber.latency_stats(), aggregated in run_asr_eval
  document text extraction accuracy
      -> extraction_accuracy()
  answer correctness and citation support
      -> citation_support() for the automatic half; the human half is what the
         bilingual annotators score

Arabic scoring note: hypothesis and reference are normalised identically
(`normalise_arabic`) before alignment. Without it, WER largely measures whether
the model wrote أ or ا, which is not what is being compared.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from ..types import TranscriptSegment
from ..utils import detect_language, normalise_arabic, normalise_whitespace

# The Arabic block is kept whole for its letters and diacritics, but it also
# holds Arabic punctuation (، ؛ ؟ ٪ ۔ ؍ ؞), which is stripped like any other.
_PUNCT = re.compile(r"[^\w\s؀-ۿ]|[،؛؟٪۔؍؞]")


def normalise_for_scoring(text: str, arabic: bool = True) -> str:
    """Lowercase, strip punctuation, and fold Arabic orthography."""
    text = text.strip().lower()
    text = _PUNCT.sub(" ", text)
    if arabic:
        text = normalise_arabic(text)
    return normalise_whitespace(text)


def _tokens(text: str) -> list[str]:
    return text.split()


# --------------------------------------------------------------------------- #
# Edit-distance rates
# --------------------------------------------------------------------------- #

@dataclass
class ErrorRate:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    reference_length: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        if self.reference_length == 0:
            # An empty reference with any hypothesis is fully wrong; with an
            # empty hypothesis it is trivially right.
            return 0.0 if self.insertions == 0 else 1.0
        return self.errors / self.reference_length

    def __add__(self, other: ErrorRate) -> ErrorRate:
        return ErrorRate(
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
            self.reference_length + other.reference_length,
        )

    def to_dict(self) -> dict:
        return {
            "wer": round(self.rate, 4),
            "errors": self.errors,
            "substitutions": self.substitutions,
            "deletions": self.deletions,
            "insertions": self.insertions,
            "reference_words": self.reference_length,
        }


def _levenshtein(ref: Sequence[str], hyp: Sequence[str]) -> ErrorRate:
    """Alignment counts, not just a distance.

    The breakdown matters diagnostically: an adapted model that trades deletions
    for substitutions is doing something different from one that simply improves,
    and a single rate hides that.
    """
    n, m = len(ref), len(hyp)
    if n == 0:
        return ErrorRate(insertions=m, reference_length=0)
    if m == 0:
        return ErrorRate(deletions=n, reference_length=n)

    # dp[i][j] = (cost, subs, dels, ins)
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)] + [(0, 0, 0, 0)] * m
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                cur[j] = prev[j - 1]
                continue
            sub = (prev[j - 1][0] + 1, prev[j - 1][1] + 1, prev[j - 1][2], prev[j - 1][3])
            dele = (prev[j][0] + 1, prev[j][1], prev[j][2] + 1, prev[j][3])
            ins = (cur[j - 1][0] + 1, cur[j - 1][1], cur[j - 1][2], cur[j - 1][3] + 1)
            cur[j] = min(sub, dele, ins, key=lambda t: t[0])
        prev = cur

    _, subs, dels, ins = prev[m]
    return ErrorRate(subs, dels, ins, n)


def wer(reference: str, hypothesis: str, arabic: bool = True) -> ErrorRate:
    """Word error rate with an alignment breakdown."""
    ref = _tokens(normalise_for_scoring(reference, arabic))
    hyp = _tokens(normalise_for_scoring(hypothesis, arabic))
    return _levenshtein(ref, hyp)


def cer(reference: str, hypothesis: str, arabic: bool = True) -> float:
    """Character error rate — the fairer headline for Arabic morphology.

    Arabic attaches clitics to the word, so one wrong affix costs a whole word in
    WER. CER is reported alongside WER for that reason.
    """
    ref = list(normalise_for_scoring(reference, arabic).replace(" ", ""))
    hyp = list(normalise_for_scoring(hypothesis, arabic).replace(" ", ""))
    return _levenshtein(ref, hyp).rate


# --------------------------------------------------------------------------- #
# Variety breakdown
# --------------------------------------------------------------------------- #

VARIETIES = ("emirati", "msa", "english", "code_switched")


def classify_variety(reference: str, declared: str | None = None) -> str:
    """Which reported bucket an utterance belongs to (§4).

    A declared annotation always wins: Emirati and MSA are the same script, so no
    automatic rule can separate them, and the evaluation set is annotated. The
    fallback only distinguishes what script can: Arabic, English, or both.
    """
    if declared:
        d = declared.strip().lower()
        if d in VARIETIES:
            return d
        if d in ("ar", "arabic", "gulf", "dialect", "emirati_arabic"):
            return "emirati"
        if d in ("modern_standard_arabic", "fusha", "standard"):
            return "msa"
        if d in ("en", "eng"):
            return "english"
        if d in ("mixed", "cs", "code-switched", "codeswitched"):
            return "code_switched"

    lang = detect_language(reference)
    if lang == "mixed":
        return "code_switched"
    if lang == "en":
        return "english"
    # Unlabelled Arabic cannot be split into Emirati vs MSA by script alone.
    return "msa"


@dataclass
class VarietyReport:
    per_variety: dict[str, ErrorRate] = field(default_factory=dict)
    per_variety_cer: dict[str, list[float]] = field(default_factory=dict)
    overall: ErrorRate = field(default_factory=ErrorRate)
    n_utterances: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        out = {"overall": self.overall.to_dict(), "by_variety": {}}
        for v, er in self.per_variety.items():
            cers = self.per_variety_cer.get(v, [])
            out["by_variety"][v] = {
                **er.to_dict(),
                "cer": round(sum(cers) / len(cers), 4) if cers else None,
                "n_utterances": self.n_utterances.get(v, 0),
            }
        return out


def wer_by_variety(
    pairs: Iterable[tuple[str, str]] | Iterable[tuple[str, str, str | None]],
) -> VarietyReport:
    """WER and CER per variety.

    `pairs` is (reference, hypothesis) or (reference, hypothesis, variety).
    Aggregating at the corpus level (total errors / total reference words) rather
    than averaging per-utterance rates — a short utterance must not weigh as much
    as a long one.
    """
    report = VarietyReport()
    for item in pairs:
        if len(item) == 3:
            ref, hyp, declared = item
        else:
            (ref, hyp), declared = item, None
        variety = classify_variety(ref, declared)
        er = wer(ref, hyp)
        report.per_variety[variety] = report.per_variety.get(variety, ErrorRate()) + er
        report.per_variety_cer.setdefault(variety, []).append(cer(ref, hyp))
        report.n_utterances[variety] = report.n_utterances.get(variety, 0) + 1
        report.overall = report.overall + er
    return report


# --------------------------------------------------------------------------- #
# Speaker assignment
# --------------------------------------------------------------------------- #

def diarization_error(
    segments: list[TranscriptSegment],
    reference: dict[str, str],
) -> dict:
    """Speaker assignment error over segments with a reference label.

    Reported as a confusion-free accuracy plus a separate unassigned count,
    because a missing label and a wrong label are different failures: the first
    leaves the record silent about who spoke, the second misstates it.
    """
    scored = [s for s in segments if s.id in reference]
    if not scored:
        return {"n": 0}

    # Diarization labels are arbitrary, so map each predicted label to the
    # reference label it most often co-occurs with before counting errors.
    counts: dict[str, dict[str, int]] = {}
    for s in scored:
        if s.speaker:
            counts.setdefault(s.speaker, {})
            ref = reference[s.id]
            counts[s.speaker][ref] = counts[s.speaker].get(ref, 0) + 1
    best: dict[str, str] = {
        pred: max(refs.items(), key=lambda kv: kv[1])[0] for pred, refs in counts.items()
    }

    correct = unassigned = wrong = 0
    for s in scored:
        if not s.speaker:
            unassigned += 1
        elif best.get(s.speaker) == reference[s.id]:
            correct += 1
        else:
            wrong += 1

    n = len(scored)
    return {
        "n": n,
        "correct": correct,
        "wrong": wrong,
        "unassigned": unassigned,
        "accuracy": round(correct / n, 4),
        "error_rate": round((wrong + unassigned) / n, 4),
        "confusion_rate": round(wrong / n, 4),
        "label_map": best,
    }


# --------------------------------------------------------------------------- #
# Grounding
# --------------------------------------------------------------------------- #

def citation_support(answers: list, gold: dict[str, list[str]] | None = None) -> dict:
    """Automatic half of the answer evaluation.

    Measures what can be checked without a human: did an answer claimed as
    available actually cite resolvable evidence, and was an "unavailable" verdict
    the right call. Whether the answer is *correct* is left to the bilingual
    annotators (§4); precision over gold citations is computed when gold is given.
    """
    if not answers:
        return {"n": 0}

    available = [a for a in answers if a.available]
    cited = [a for a in available if a.citations]
    unsupported = [a for a in available if not a.citations]
    declined = [a for a in answers if not a.available]

    out = {
        "n": len(answers),
        "available": len(available),
        "declined": len(declined),
        "unsupported_claims": len(unsupported),
        "citation_rate": round(len(cited) / len(available), 4) if available else None,
        "decline_rate": round(len(declined) / len(answers), 4),
    }

    if gold:
        precisions, recalls = [], []
        for a in answers:
            expected = gold.get(a.question)
            if not expected:
                continue
            got = set(a.citations)
            want = set(expected)
            if got:
                precisions.append(len(got & want) / len(got))
            recalls.append(len(got & want) / len(want) if want else 0.0)
        if precisions:
            out["citation_precision"] = round(sum(precisions) / len(precisions), 4)
        if recalls:
            out["citation_recall"] = round(sum(recalls) / len(recalls), 4)
    return out


def extraction_accuracy(extracted: str, reference: str) -> dict:
    """Document text extraction accuracy (§4), as CER plus a coverage ratio.

    CER alone hides truncation — an extractor that drops half a page can still
    score well on what it kept — so the length ratio is reported beside it.
    """
    ref_norm = normalise_for_scoring(reference)
    hyp_norm = normalise_for_scoring(extracted)
    return {
        "cer": round(cer(reference, extracted), 4),
        "wer": round(wer(reference, extracted).rate, 4),
        "coverage": round(len(hyp_norm) / len(ref_norm), 4) if ref_norm else 0.0,
        "reference_chars": len(ref_norm),
        "extracted_chars": len(hyp_norm),
    }
