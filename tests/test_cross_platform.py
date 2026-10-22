"""Backend resolution, language restriction and TTS chunking — no model downloads."""
from types import SimpleNamespace

import numpy as np
import pytest

from full_sight import device
from full_sight.asr import whisper_backend as wb
from full_sight.config import settings
from full_sight.tts.synth import _speech_chunks


def test_explicit_backends_are_never_overridden():
    assert device.resolve_asr_backend("transformers") == "transformers"
    assert device.resolve_llm_backend("vllm") == "vllm"
    assert device.resolve_tts_backend("edge") == "edge"


def test_auto_asr_prefers_faster_whisper_off_apple(monkeypatch):
    monkeypatch.setattr(device, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(device, "_has_module", lambda name: name == "faster_whisper")
    assert device.resolve_asr_backend("auto") == "faster_whisper"
    monkeypatch.setattr(device, "_has_module", lambda name: False)
    assert device.resolve_asr_backend("auto") == "transformers"


def test_auto_asr_uses_mlx_on_apple(monkeypatch):
    monkeypatch.setattr(device, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(device, "_has_module", lambda name: True)
    assert device.resolve_asr_backend("auto") == "mlx"
    assert device.resolve_llm_backend("auto") == "mlx"


def test_baseline_model_follows_the_runtime():
    assert wb.resolve_model_id("baseline", "mlx") == settings.asr_model_baseline
    assert wb.resolve_model_id("baseline", "faster_whisper") == settings.asr_model_baseline_ct2
    assert wb.resolve_model_id("baseline", "transformers") == settings.asr_model_baseline_hf


def test_adapted_falls_back_to_transformers_without_ct2(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "asr_model_adapted", tmp_path)
    assert wb.resolve_backend("adapted", "mlx") == "transformers"
    assert wb.resolve_backend("adapted", "faster_whisper") == "transformers"
    (tmp_path / wb.CT2_SUBDIR).mkdir()
    (tmp_path / wb.CT2_SUBDIR / "model.bin").write_bytes(b"")
    assert wb.resolve_backend("adapted", "faster_whisper") == "faster_whisper"
    assert wb.resolve_model_id("adapted", "faster_whisper") == str(tmp_path / wb.CT2_SUBDIR)


def test_cohere_checkpoint_selects_the_cohere_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "asr_model_adapted", tmp_path)
    (tmp_path / "config.json").write_text('{"model_type": "cohere_asr"}', encoding="utf-8")
    for requested in ("auto", "mlx", "transformers", "faster_whisper"):
        assert wb.resolve_backend("adapted", requested) == "cohere"
    assert wb.load_asr("adapted", "auto").backend == "cohere"
    assert wb.resolve_model_id("adapted", "cohere") == str(tmp_path)
    assert wb.resolve_model_id("baseline", "cohere") == settings.asr_model_baseline_cohere


def test_whisper_checkpoint_is_not_mistaken_for_cohere(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "asr_model_adapted", tmp_path)
    (tmp_path / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    assert wb.resolve_backend("adapted", "transformers") == "transformers"


class _FakeFasterWhisper:
    """Detects Persian first, as Whisper does on some Gulf Arabic."""

    def __init__(self):
        self.calls = []

    def transcribe(self, audio, language=None, **kwargs):
        self.calls.append(language)
        assert kwargs["task"] == "transcribe"
        detected = language or "fa"
        info = SimpleNamespace(language=detected,
                               all_language_probs=[("fa", 0.5), ("ar", 0.3), ("en", 0.2)])
        word = SimpleNamespace(word=" مرحبا", start=0.0, end=0.5, probability=0.9)
        seg = SimpleNamespace(start=0.0, end=0.5, text=" مرحبا", avg_logprob=-0.2,
                              no_speech_prob=0.01, words=[word])
        return iter([seg]), info


def test_detection_outside_arabic_english_is_redone(monkeypatch):
    monkeypatch.setattr(settings, "asr_language", None)
    monkeypatch.setattr(settings, "asr_allowed_languages", ["ar", "en"])
    asr = wb.WhisperASR("fake", "faster_whisper")
    asr._model = _FakeFasterWhisper()
    result = asr.transcribe(np.zeros(16000, dtype=np.float32))
    assert asr._model.calls == [None, "ar"]
    assert result.language == "ar"
    assert result.segments[0]["words"][0]["word"] == " مرحبا"


def test_pinned_meeting_language_is_not_redetected(monkeypatch):
    monkeypatch.setattr(settings, "asr_language", "en")
    asr = wb.WhisperASR("fake", "faster_whisper")
    asr._model = _FakeFasterWhisper()
    asr.transcribe(np.zeros(16000, dtype=np.float32))
    assert asr._model.calls == ["en"]


@pytest.mark.parametrize("text, expected", [("مرحبا بكم", "ar"), ("hello there", "en"),
                                            ("الاجتماع about the budget", "ar")])
def test_script_fallback_for_backends_without_probabilities(monkeypatch, text, expected):
    monkeypatch.setattr(settings, "asr_allowed_languages", ["ar", "en"])
    assert wb._allowed_from_script(text) == expected


def test_speech_chunks_stay_short_and_lose_nothing():
    text = "ملخص الاجتماع.\n" + " ".join(["The budget was approved by the committee."] * 20)
    chunks = _speech_chunks(text, limit=120)
    assert all(len(c) <= 120 for c in chunks)
    assert " ".join(chunks).split() == text.split()
