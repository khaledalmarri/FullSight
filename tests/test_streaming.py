"""The streaming commit rule, tested without loading Whisper.

A fake backend returns scripted decodes, so the agreement logic can be exercised
directly — including the case it exists to prevent: the same words being committed
twice because a re-decode moved their timestamps.
"""

import numpy as np
import pytest

from full_sight.asr.streaming import StreamingTranscriber, Word, _collapse_loops
from full_sight.asr.whisper_backend import ASRResult
from full_sight.config import settings


class FakeASR:
    """Returns a scripted decode per call, in word-timestamp form.

    Scripts are written in absolute meeting time, and the fake converts them to
    times relative to the buffer it was handed — which is what Whisper does. That
    detail matters: a fake that reported constant relative times while the buffer
    was being trimmed would drift the absolute times forward and make committed
    words look new, so the test would fail for a reason the real system does not
    have.
    """

    condition = "baseline"
    backend = "fake"
    model_id = "fake"

    def __init__(self, scripts):
        self.scripts = list(scripts)
        self.calls = 0
        self.transcriber = None

    def load(self):
        pass

    @property
    def _offset(self) -> float:
        return self.transcriber._buffer_start if self.transcriber else 0.0

    def transcribe(self, audio, language=None, initial_prompt=None):
        script = self.scripts[min(self.calls, len(self.scripts) - 1)]
        self.calls += 1
        if script is None:
            return ASRResult("", "unknown")
        off = self._offset
        words = [
            {"word": t, "start": s - off, "end": e - off, "probability": 0.9}
            for t, s, e in script
            # Whisper only reports what is still in the buffer it was given.
            if e - off > 0
        ]
        if not words:
            return ASRResult("", "unknown")
        text = "".join(w["word"] for w in words)
        return ASRResult(
            text=text.strip(),
            language="en",
            segments=[{
                "start": words[0]["start"], "end": words[-1]["end"],
                "text": text.strip(), "avg_logprob": -0.2,
                "no_speech_prob": 0.01, "words": words,
            }],
        )


class LoudSource:
    """Audio that always passes the speech gate."""

    def __init__(self, ticks):
        self.sample_rate = settings.sample_rate
        self.ticks = ticks

    def frames(self):
        n = int(settings.chunk_seconds * self.sample_rate)
        rng = np.random.default_rng(0)
        for _ in range(self.ticks):
            yield (rng.standard_normal(n) * 0.2).astype(np.float32)

    def close(self):
        pass


def _transcriber(scripts):
    fake = FakeASR(scripts)
    t = StreamingTranscriber(asr=fake)
    fake.transcriber = t
    return t


def _run(scripts, ticks):
    t = _transcriber(scripts)
    list(t.run(LoudSource(ticks)))
    return t


class TestLocalAgreement:
    def test_nothing_commits_from_a_single_decode(self):
        # Agreement needs two decodes; one is not evidence of stability. It shows
        # as a provisional caption, and only the end-of-stream settle commits it.
        t = _transcriber([[(" hello", 0.0, 0.5)]])
        first = next(t.run(LoudSource(3)))
        assert first.final == []
        assert first.partial == "hello"

    def test_agreed_prefix_is_committed(self):
        t = _run([
            [(" the", 0.0, 0.3), (" budget.", 0.3, 0.8)],
            [(" the", 0.0, 0.3), (" budget.", 0.3, 0.8)],
        ], ticks=2)
        assert t.transcript_text == "the budget."

    def test_disagreement_is_not_committed(self):
        # Second decode revises the word, so neither reading is settled yet.
        t = _transcriber([
            [(" approved", 0.0, 0.5)],
            [(" rejected", 0.0, 0.5)],
        ])
        list(t.run(LoudSource(2)))
        # Settling at the end commits the latest reading, not both.
        assert t.transcript_text in ("approved", "rejected")
        assert "approved rejected" not in t.transcript_text

    def test_repeated_decode_does_not_commit_the_same_words_twice(self):
        """The bug the committed-frontier separation exists to prevent.

        Every tick returns the same sentence with a slightly later end time, as a
        sliding window genuinely does. A time-boundary rule re-emits it each tick.
        """
        script = [(" the", 0.0, 0.4), (" allocation", 0.4, 1.2), (" is", 1.2, 1.5),
                  (" four", 1.5, 2.0), (" million.", 2.0, 2.6)]
        drifted = [(w, s + 0.05, e + 0.05) for w, s, e in script]
        t = _run([script, script, drifted, drifted, script], ticks=6)
        assert t.transcript_text.count("allocation") == 1
        assert t.transcript_text == "the allocation is four million."

    def test_growing_decode_commits_only_the_new_suffix(self):
        first = [(" good", 0.0, 0.4), (" morning.", 0.4, 0.9)]
        grown = first + [(" today", 1.6, 2.0), (" we", 2.0, 2.2), (" review.", 2.2, 2.8)]
        t = _run([first, first, grown, grown], ticks=4)
        assert t.transcript_text == "good morning. today we review."

    def test_segments_break_on_sentence_punctuation(self):
        script = [(" first.", 0.0, 0.6), (" second.", 0.6, 1.3)]
        t = _run([script, script], ticks=2)
        assert [s.text for s in t.segments] == ["first.", "second."]

    def test_silence_settles_provisional_text(self):
        class Source:
            sample_rate = settings.sample_rate

            def frames(self):
                n = int(settings.chunk_seconds * self.sample_rate)
                rng = np.random.default_rng(1)
                yield (rng.standard_normal(n) * 0.2).astype(np.float32)
                yield (rng.standard_normal(n) * 0.2).astype(np.float32)
                yield np.zeros(n, dtype=np.float32)   # silence

            def close(self):
                pass

        # No sentence-final punctuation: only a pause can settle it.
        script = [(" no", 0.0, 0.3), (" full", 0.3, 0.6), (" stop", 0.6, 1.0)]
        t = _transcriber([script, script, None])
        list(t.run(Source()))
        assert t.transcript_text == "no full stop"

    def test_latency_is_recorded_per_segment(self):
        script = [(" done.", 0.0, 0.5)]
        t = _run([script, script], ticks=2)
        stats = t.latency_stats()
        assert stats["n"] == len(t.segments) == 1
        assert stats["median_s"] >= 0.0

    def test_empty_decodes_produce_nothing(self):
        t = _run([None, None, None], ticks=3)
        assert t.segments == []
        assert t.transcript_text == ""


class TestWordKey:
    def test_punctuation_and_case_do_not_break_agreement(self):
        assert Word(" Budget,", 0, 1).key == Word(" budget", 0, 1).key

    def test_different_words_do_not_agree(self):
        assert Word(" budget", 0, 1).key != Word(" deficit", 0, 1).key


class TestCollapseLoops:
    @pytest.mark.parametrize("text,expected", [
        ("yes yes yes yes", "yes"),
        ("a b a b a b c", "a b c"),
        ("very very good", "very very good"),          # below threshold
        ("the budget was approved", "the budget was approved"),
        ("قبل الوصول على الوصول على الوصول على النهاية", "قبل الوصول على النهاية"),
    ])
    def test_cases(self, text, expected):
        assert _collapse_loops(text) == expected


class TestHallucinationFilter:
    def _t(self):
        return _transcriber([None])

    def test_known_boilerplate_rejected(self):
        assert self._t()._is_hallucination(
            {"text": "Thanks for watching", "no_speech_prob": 0.1, "avg_logprob": -0.3})

    def test_high_no_speech_short_text_rejected(self):
        assert self._t()._is_hallucination(
            {"text": "Okay.", "no_speech_prob": 0.95, "avg_logprob": -0.3})

    def test_very_low_logprob_rejected(self):
        assert self._t()._is_hallucination(
            {"text": "some plausible words", "no_speech_prob": 0.1, "avg_logprob": -2.0})

    def test_whole_segment_loop_rejected(self):
        assert self._t()._is_hallucination(
            {"text": "na na na na na na na", "no_speech_prob": 0.1, "avg_logprob": -0.3})

    def test_cohere_music_label_rejected_without_scores(self):
        # Cohere segments carry neither a silence score nor a log-probability.
        assert self._t()._is_hallucination({"text": "موسيقى", "avg_logprob": None, "words": None})
        assert not self._t()._is_hallucination(
            {"text": "أهلاً حياكم الله في حلقة جديدة.", "avg_logprob": None, "words": None})

    def test_real_speech_kept(self):
        assert not self._t()._is_hallucination(
            {"text": "The allocation is fourteen million dirhams.",
             "no_speech_prob": 0.02, "avg_logprob": -0.25})

    def test_embedded_boilerplate_stripped_from_good_speech(self):
        out = self._t()._strip_hallucinated_spans(
            "حسنا سأعد الوثيقة اشتركوا في القناة المحدثة")
        assert "اشتركوا" not in out
        assert "سأعد الوثيقة" in out


class SegmentASR:
    """A transformers-like backend: one text per decode, no word timings."""

    condition = "adapted"
    backend = "transformers"
    model_id = "fake"

    def __init__(self):
        self.decoded = []

    def load(self):
        pass

    def transcribe(self, audio, language=None, initial_prompt=None):
        seconds = round(len(audio) / settings.sample_rate, 1)
        self.decoded.append(seconds)
        text = f"utterance of {seconds} seconds."
        return ASRResult(text, "en", segments=[{"start": 0.0, "end": seconds, "text": text}])


class ScriptedSource:
    """Speech and silence in 0.5 s blocks: ('speech', 3.0), ('silence', 1.0), ..."""

    def __init__(self, plan):
        self.plan = plan

    def frames(self):
        block = int(0.5 * settings.sample_rate)
        for kind, seconds in self.plan:
            for _ in range(int(seconds / 0.5)):
                level = 0.1 if kind == "speech" else 0.0
                yield np.full(block, level, dtype=np.float32)


def test_backends_without_word_timings_use_utterance_mode(monkeypatch):
    monkeypatch.setattr(settings, "streaming_mode", "auto")
    for backend, mode in (("transformers", "utterance"), ("cohere", "utterance"), ("fake", "agreement")):
        asr = SegmentASR()
        asr.backend = backend
        assert StreamingTranscriber(asr=asr).mode == mode


class TestUtteranceMode:
    def run(self, plan, partials=False):
        asr = SegmentASR()
        tr = StreamingTranscriber(asr=asr)
        tr.partials = partials
        list(tr.run(ScriptedSource(plan)))
        return tr, asr

    def test_auto_selects_utterance_mode_without_word_timings(self):
        assert StreamingTranscriber(asr=SegmentASR()).mode == "utterance"
        assert StreamingTranscriber(asr=FakeASR([None])).mode == "agreement"

    def test_each_utterance_is_decoded_once_and_nothing_is_lost(self):
        tr, asr = self.run([("speech", 3.0), ("silence", 1.0), ("speech", 9.0), ("silence", 1.0)])
        # Pause detection ends each utterance; continuous 9 s speech is not cut or dropped.
        assert len(tr.segments) == 2
        assert asr.decoded[1] >= 9.0
        assert tr.segments[1].start >= tr.segments[0].end

    def test_long_monologue_is_cut_not_discarded(self):
        tr, asr = self.run([("speech", 45.0)])
        total = sum(asr.decoded)
        assert total >= 45.0  # every second of speech was decoded exactly once
        assert all(d <= settings.utterance_max_seconds for d in asr.decoded)

    def test_silence_alone_produces_nothing(self):
        tr, asr = self.run([("silence", 5.0)])
        assert tr.segments == [] and asr.decoded == []

    def test_provisional_captions_are_never_committed(self):
        tr, _ = self.run([("speech", 3.0), ("silence", 1.0)], partials=True)
        assert len(tr.segments) == 1


class NoisyRoomSource(ScriptedSource):
    """As ScriptedSource, but 'silence' is a steady hum above the fixed VAD threshold."""

    def frames(self):
        block = int(0.5 * settings.sample_rate)
        for kind, seconds in self.plan:
            for _ in range(int(seconds / 0.5)):
                level = 0.1 if kind == "speech" else 2 * settings.vad_energy_threshold
                yield np.full(block, level, dtype=np.float32)


def test_room_hum_does_not_hold_an_utterance_open():
    asr = SegmentASR()
    tr = StreamingTranscriber(asr=asr)
    tr.partials = False
    list(tr.run(NoisyRoomSource([("silence", 3.0), ("speech", 3.0), ("silence", 1.0),
                                 ("speech", 3.0), ("silence", 1.0)])))
    # Each pause in the hum ends an utterance, instead of one decode at the cap.
    assert len(tr.segments) == 2
    assert all(d < settings.utterance_max_seconds for d in asr.decoded)
