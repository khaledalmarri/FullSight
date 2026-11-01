"""Meeting vocabulary for the Whisper prompt, and when it is (not) sent."""

import numpy as np

from full_sight.asr.streaming import StreamingTranscriber
from full_sight.asr.terms import meeting_terms, read_glossary
from full_sight.asr.whisper_backend import ASRResult
from full_sight.config import settings
from full_sight.types import AgendaItem, Passage


def doc(text, i=0):
    return Passage(id=f"d{i}", text=text, source="brief.docx", locator=f"p. {i}")


def test_terms_rank_glossary_agenda_then_document_names():
    passages = [
        doc("The ICV certificate is issued by the Ministry of Industry. ICV applies to all bids.", 1),
        doc("هيئة تنظيم الاتصالات وافقت على مشروع البوابة الرقمية. The Ministry of Industry agreed.", 2),
    ]
    agenda = [AgendaItem(id="a", title_en="Hosting Costs", title_ar="تكاليف الاستضافة")]
    terms = meeting_terms(passages, agenda, glossary=["TDRA"], max_chars=400)
    parts = terms.split(", ")
    assert parts[:3] == ["TDRA", "Hosting Costs", "تكاليف الاستضافة"]
    assert "ICV" in parts and "Ministry of Industry" in parts
    assert any(p.startswith("هيئة تنظيم") for p in parts)
    assert "The" not in parts


def test_terms_fit_the_prompt_budget():
    passages = [doc(" ".join(f"Project Alpha{i} Beta{i}" for i in range(200)))]
    terms = meeting_terms(passages, max_chars=160)
    assert terms and len(terms) <= 160


def test_no_sources_means_no_prompt():
    assert meeting_terms([], [], []) is None


def test_glossary_skips_comments_and_missing_files(tmp_path):
    f = tmp_path / "glossary.txt"
    f.write_text("# org terms\nICV\n\nدائرة الأراضي\n", encoding="utf-8")
    assert read_glossary(f) == ["ICV", "دائرة الأراضي"]
    assert read_glossary(tmp_path / "absent.txt") == []


class PromptRecorder:
    condition = "adapted"
    backend = "transformers"
    model_id = "fake"

    def __init__(self):
        self.prompts = []

    def load(self):
        pass

    def transcribe(self, audio, language=None, initial_prompt=None):
        self.prompts.append(initial_prompt)
        return ASRResult("hello there.", "en", segments=[{"start": 0.0, "end": 1.0, "text": "hello there."}])


class Speech:
    def frames(self):
        block = int(0.5 * settings.sample_rate)
        for kind, n in (("speech", 4), ("silence", 3), ("speech", 4), ("silence", 3)):
            for _ in range(n):
                yield np.full(block, 0.1 if kind == "speech" else 0.0, dtype=np.float32)


def run(monkeypatch, enabled):
    monkeypatch.setattr(settings, "asr_term_prompt", enabled)
    asr = PromptRecorder()
    tr = StreamingTranscriber(asr=asr)
    tr.partials = False
    tr.terms = "ICV, TDRA"
    list(tr.run(Speech()))
    return asr.prompts


def test_utterance_mode_sends_no_prompt_unless_enabled(monkeypatch):
    assert set(run(monkeypatch, False)) == {None}


def test_enabled_prompt_carries_terms_then_recent_speech(monkeypatch):
    prompts = run(monkeypatch, True)
    assert prompts[0] == "ICV, TDRA"
    assert prompts[-1].startswith("ICV, TDRA. ") and "hello there." in prompts[-1]
