"""Session behaviour and the approval gate, all without loading a model."""

import numpy as np
import pytest

from full_sight.diarize.diarizer import SpeakerRegistry, assign_speakers
from full_sight.tts.synth import TTSError, summary_to_speech_text, synthesise
from full_sight.types import ActionItem, MeetingSummary, SpeakerTurn, TranscriptSegment


class TestCaptionRendering:
    def test_original_is_returned_verbatim(self):
        s = TranscriptSegment(id="1", start=0, end=1, text="hello")
        assert s.display("original") == "hello"

    def test_translation_used_when_cached(self):
        s = TranscriptSegment(id="1", start=0, end=1, text="hello",
                              translations={"ar": "مرحبا"})
        assert s.display("ar") == "مرحبا"

    def test_falls_back_to_original_when_untranslated(self):
        s = TranscriptSegment(id="1", start=0, end=1, text="hello")
        assert s.display("ar") == "hello"

    def test_timestamp_format(self):
        assert TranscriptSegment(id="1", start=125.4, end=130, text="x").timestamp() == "02:05"


class TestSpeakerAssignment:
    def test_majority_overlap_wins(self):
        segs = [TranscriptSegment(id="a", start=0.0, end=3.0, text="x")]
        turns = [SpeakerTurn(0.0, 2.5, "SPEAKER_00"), SpeakerTurn(2.5, 3.0, "SPEAKER_01")]
        assign_speakers(segs, turns)
        assert segs[0].speaker == "SPEAKER_00"

    def test_insufficient_overlap_leaves_it_unlabelled(self):
        # A wrong attribution in a meeting record is worse than a missing one.
        segs = [TranscriptSegment(id="a", start=0.0, end=10.0, text="x")]
        turns = [SpeakerTurn(9.9, 10.0, "SPEAKER_00")]
        assign_speakers(segs, turns)
        assert segs[0].speaker is None

    def test_no_turns_is_a_no_op(self):
        segs = [TranscriptSegment(id="a", start=0, end=1, text="x")]
        assert assign_speakers(segs, [])[0].speaker is None


class TestSpeakerRegistry:
    def test_mapping_records_that_it_is_an_assertion(self):
        r = SpeakerRegistry()
        r.assert_identity("SPEAKER_00", "ahmed@example.ae", by="host")
        assert r.display_name("SPEAKER_00") == "ahmed@example.ae"
        assert r.basis["SPEAKER_00"] == "asserted by host"
        assert "not voice verification" in r.to_dict()["note"]

    def test_unmapped_label_shows_the_label(self):
        assert SpeakerRegistry().display_name("SPEAKER_03") == "SPEAKER_03"

    def test_no_label_at_all(self):
        assert SpeakerRegistry().display_name(None) == "Unknown speaker"

    def test_apply_does_not_overwrite_diarizer_output(self):
        # Overwriting would make speaker error unmeasurable after a remapping.
        segs = [TranscriptSegment(id="a", start=0, end=1, text="x", speaker="SPEAKER_00")]
        r = SpeakerRegistry()
        r.assert_identity("SPEAKER_00", "ahmed@example.ae")
        r.apply(segs)
        assert segs[0].speaker == "SPEAKER_00"


class TestApprovalGate:
    def test_unapproved_text_is_refused(self, tmp_path):
        with pytest.raises(TTSError, match="unapproved"):
            synthesise("secret text", "en", tmp_path / "out.mp3", approved=False)

    def test_empty_text_is_refused_even_when_approved(self, tmp_path):
        with pytest.raises(TTSError, match="nothing"):
            synthesise("   ", "en", tmp_path / "out.mp3", approved=True)


class TestSummarySpeechText:
    def _summary(self):
        return MeetingSummary(
            topics_en=["Budget"], topics_ar=["الميزانية"],
            decisions_en=["Four million for the platform"],
            decisions_ar=["أربعة ملايين للمنصة"],
            actions=[ActionItem("إعداد الوثيقة", "Prepare the document", owner="Fatima")],
        )

    def test_english_prose_names_the_owner(self):
        out = summary_to_speech_text(self._summary(), "en")
        assert "Meeting summary" in out
        assert "Prepare the document" in out
        assert "Owner: Fatima" in out

    def test_arabic_prose_uses_arabic_headings(self):
        out = summary_to_speech_text(self._summary(), "ar")
        assert "ملخص الاجتماع" in out
        assert "أربعة ملايين للمنصة" in out

    def test_unowned_action_is_read_as_such_not_dropped(self):
        s = MeetingSummary(actions=[ActionItem("مهمة", "A task", owner=None)])
        out = summary_to_speech_text(s, "en")
        assert "A task" in out
        assert "No owner was named" in out

    def test_empty_summary_says_nothing_was_recorded(self):
        out = summary_to_speech_text(MeetingSummary(), "en")
        assert "No explicit decisions" in out
        assert "No action items" in out


class TestAudioSources:
    def test_file_source_replays_the_whole_signal(self, tmp_path):
        sf = pytest.importorskip("soundfile")
        from full_sight.audio.sources import FileSource
        from full_sight.config import settings

        sr = settings.sample_rate
        tone = (0.2 * np.sin(2 * np.pi * 220 * np.arange(sr * 2) / sr)).astype(np.float32)
        path = tmp_path / "tone.wav"
        sf.write(path, tone, sr)

        src = FileSource(path, realtime=False)
        assert src.duration == pytest.approx(2.0, abs=0.05)
        got = np.concatenate(list(src.frames()))
        assert len(got) == pytest.approx(len(tone), abs=sr * 0.05)

    def test_mixed_source_sums_and_scales(self, tmp_path):
        sf = pytest.importorskip("soundfile")
        from full_sight.audio.sources import FileSource, MixedSource
        from full_sight.config import settings

        sr = settings.sample_rate
        a = np.full(sr, 0.5, dtype=np.float32)
        b = np.full(sr, 0.3, dtype=np.float32)
        pa, pb = tmp_path / "a.wav", tmp_path / "b.wav"
        sf.write(pa, a, sr)
        sf.write(pb, b, sr)

        mixed = MixedSource([FileSource(pa, realtime=False), FileSource(pb, realtime=False)])
        out = np.concatenate(list(mixed.frames()))
        assert out.size > 0
        # Halved sum, so a two-source mix cannot clip.
        assert float(np.mean(out)) == pytest.approx(0.4, abs=0.02)


class TestDiarizerDegradation:
    """Diarization is optional; its absence must not cost the transcript."""

    def test_gated_model_yields_no_turns_instead_of_raising(self, monkeypatch):
        from full_sight.diarize.diarizer import Diarizer

        d = Diarizer()

        def boom():
            # The message is what the hint keys on, not the exception class, so a
            # plain error with the same wording exercises the same path.
            raise RuntimeError("403 Client Error. Access to model is restricted.")

        monkeypatch.setattr(d, "load", boom)
        assert d.diarize("ignored.wav") == []

    def test_access_hint_names_the_model_and_the_two_steps(self):
        from full_sight.diarize.diarizer import Diarizer

        hint = Diarizer()._access_hint(RuntimeError("403 restricted"))
        assert "speaker-diarization-community-1" in hint
        assert "accept the terms" in hint
        assert "huggingface-cli login" in hint

    def test_unexpected_error_is_not_dressed_up_as_a_permissions_problem(self):
        from full_sight.diarize.diarizer import Diarizer

        hint = Diarizer()._access_hint(MemoryError("out of memory"))
        assert "accept the terms" not in hint
        assert "MemoryError" in hint

    def test_session_diarize_returns_zero_when_unavailable(self, monkeypatch):
        from full_sight.session.meeting import MeetingSession

        session = MeetingSession(title="t")
        session._recording_path = None      # nothing recorded
        assert session.diarize() == 0
