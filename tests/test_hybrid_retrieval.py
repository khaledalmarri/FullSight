"""Keyword + dense fusion, with the embedder replaced by a fixed fake.

The fake makes dense retrieval deliberately blind to exact strings (it only
sees a topic word), which is the failure the keyword side exists to cover.
"""

import zlib

import numpy as np
import pytest

from full_sight.config import settings
from full_sight.retrieval.keyword import KeywordIndex, tokenize
from full_sight.retrieval.store import PassageStore
from full_sight.types import Passage

TOPICS = ["budget", "hosting", "timeline", "security"]


def fake_encode(self, texts):
    vecs = []
    for t in texts:
        body = t.split(": ", 1)[-1]   # drop the e5 "query: "/"passage: " prefix
        # A small text-specific component, so topic-less texts are not identical.
        noise = np.random.default_rng(zlib.crc32(body.encode())).standard_normal(8) * 0.1
        v = np.concatenate([[1.0 if topic in body.lower() else 0.0 for topic in TOPICS], noise])
        vecs.append(v / np.linalg.norm(v))
    return np.asarray(vecs, dtype=np.float32)


@pytest.fixture
def store(monkeypatch):
    monkeypatch.setattr(PassageStore, "_encode", fake_encode)
    s = PassageStore(model_name="fake")
    s.add([
        Passage(id="p1", text="The budget review is scheduled for next month.", source="a.docx", locator="p. 1"),
        Passage(id="p2", text="The budget line PRJ-4471 covers ICV certification fees.", source="a.docx", locator="p. 2"),
        Passage(id="p3", text="Hosting will use the government cloud.", source="a.docx", locator="p. 3"),
        Passage(id="p4", text="الميزانية المعتمدة لمنصة البوابة الرقمية", source="b.pdf", locator="p. 1"),
    ], pre_chunked=True)
    return s


def test_arabic_tokens_lose_article_and_conjunction():
    assert tokenize("والميزانية المعتمدة") == ["ميزانيه", "معتمده"]
    assert tokenize("What is the PRJ-4471 budget?") == ["prj-4471", "budget"]


def test_exact_code_is_found_only_with_hybrid(store):
    q = "Which budget covers PRJ-4471?"
    dense = [h.passage.id for h in store.search(q, top_k=1, min_score=0.5, hybrid=False)]
    hybrid = [h.passage.id for h in store.search(q, top_k=1, min_score=0.5, hybrid=True)]
    assert dense != ["p2"]
    assert hybrid == ["p2"]


def test_arabic_keyword_match_with_prefixes(store):
    hits = store.search("ميزانية البوابة الرقمية", top_k=2, min_score=0.99, hybrid=True)
    assert hits and hits[0].passage.id == "p4"


def test_absent_topic_still_retrieves_nothing(store):
    # One shared common word ("the") must not admit a passage on keywords.
    # (min_score sits above the fake's chance similarity between noise vectors.)
    assert store.search("What did the minister say about tourism?",
                        min_score=0.9, hybrid=True) == []


def test_reported_score_stays_the_dense_similarity(store):
    hits = store.search("PRJ-4471", top_k=1, min_score=0.99, hybrid=True)
    assert hits[0].passage.id == "p2" and hits[0].score < 0.99


def test_index_rebuilds_after_add(store, monkeypatch):
    store.search("budget", hybrid=True)
    store.add([Passage(id="p5", text="Contract ZX-9 signed.", source="c.docx", locator="p. 1")],
              pre_chunked=True)
    assert store.search("ZX-9", min_score=0.99, hybrid=True)[0].passage.id == "p5"


def test_setting_controls_default(store, monkeypatch):
    monkeypatch.setattr(settings, "retrieval_hybrid", True)
    assert store.search("PRJ-4471", top_k=1, min_score=0.99)[0].passage.id == "p2"
    monkeypatch.setattr(settings, "retrieval_hybrid", False)
    assert store.search("PRJ-4471", top_k=1, min_score=0.99) == []


def test_coverage_rewards_rare_terms():
    idx = KeywordIndex(["budget review next month", "budget code PRJ-4471", "hosting plan"])
    q = "budget PRJ-4471"
    assert idx.coverage(q, 1) > 0.9 > idx.coverage(q, 0)
