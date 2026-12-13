"""Per-language score centring, with an embedder that has a same-language bias.

The fake gives every text a topic component and a language component, and the
language component is stronger: the failure seen with multilingual-e5-small,
where an Arabic question ranked every Arabic passage above the English passage
that answered it.
"""

import numpy as np
import pytest

from full_sight.config import settings
from full_sight.retrieval.store import PassageStore
from full_sight.types import Passage
from full_sight.utils import detect_language

TOPICS = {"start": ("start", "تبدأ"), "budget": ("budget", "الميزانية"), "audio": ("audio", "التسجيلات")}


def biased_encode(self, texts):
    vecs = []
    for t in texts:
        body = t.split(": ", 1)[-1].lower()
        topic = [1.0 if any(w in body for w in words) else 0.0 for words in TOPICS.values()]
        arabic = detect_language(body) == "ar"
        lang = [1.5, 0.0] if arabic else [0.0, 1.5]
        v = np.asarray(topic + lang, dtype=np.float32)
        vecs.append(v / np.linalg.norm(v))
    return np.asarray(vecs, dtype=np.float32)


def _passages():
    ar = [
        ("a1", "تحذف التسجيلات الصوتية بعد 30 يوماً من اعتماد المحضر."),
        ("a2", "مذكرة متطلبات أمن المعلومات لتجربة النظام."),
        ("a3", "تستثنى الاجتماعات المصنفة سرية من التجربة."),
    ]
    en = [
        ("e1", "The pilot will start on 11 January 2027."),
        ("e2", "The budget for the whole pilot is AED 96,500."),
        ("e3", "Each meeting room gets one conference microphone."),
    ]
    return [Passage(id=i, text=t, source="ar.docx" if i[0] == "a" else "en.pptx",
                    locator=i, language=detect_language(t)) for i, t in ar + en]


@pytest.fixture
def store(monkeypatch):
    monkeypatch.setattr(PassageStore, "_encode", biased_encode)
    s = PassageStore(model_name="fake")
    s.add(_passages(), pre_chunked=True)
    return s


def _ids(store, q, **kw):
    return [h.passage.id for h in store.search(q, top_k=2, min_score=0.0, hybrid=False, **kw)]


def test_arabic_question_finds_english_answer(store, monkeypatch):
    q = "متى تبدأ التجربة؟"
    monkeypatch.setattr(settings, "retrieval_language_centering", False)
    assert "e1" not in _ids(store, q)
    monkeypatch.setattr(settings, "retrieval_language_centering", True)
    assert _ids(store, q)[0] == "e1"


def test_english_question_finds_arabic_answer(store, monkeypatch):
    q = "How long are audio recordings kept?"
    monkeypatch.setattr(settings, "retrieval_language_centering", False)
    assert "a1" not in _ids(store, q)
    monkeypatch.setattr(settings, "retrieval_language_centering", True)
    assert _ids(store, q)[0] == "a1"


def test_reported_score_stays_raw_cosine(store, monkeypatch):
    monkeypatch.setattr(settings, "retrieval_language_centering", True)
    q = "متى تبدأ التجربة؟"
    hit = store.search(q, top_k=1, min_score=0.0, hybrid=False)[0]
    qv = biased_encode(None, [f"query: {q}"])[0]
    pv = biased_encode(None, [f"passage: {hit.passage.text}"])[0]
    assert hit.score == pytest.approx(float(qv @ pv), abs=1e-5)


def test_admission_still_uses_raw_score(store, monkeypatch):
    """A centred ranking must not admit passages the raw threshold rejects."""
    monkeypatch.setattr(settings, "retrieval_language_centering", True)
    hits = store.search("متى تبدأ التجربة؟", top_k=6, min_score=0.5, hybrid=False)
    assert hits and all(h.score >= 0.5 for h in hits)


def test_single_language_order_is_unchanged(monkeypatch):
    monkeypatch.setattr(PassageStore, "_encode", biased_encode)
    s = PassageStore(model_name="fake")
    s.add([p for p in _passages() if p.id.startswith("e")], pre_chunked=True)
    q = "What is the budget?"
    monkeypatch.setattr(settings, "retrieval_language_centering", False)
    before = [h.passage.id for h in s.search(q, top_k=3, min_score=0.0, hybrid=False)]
    monkeypatch.setattr(settings, "retrieval_language_centering", True)
    after = [h.passage.id for h in s.search(q, top_k=3, min_score=0.0, hybrid=False)]
    assert before == after
