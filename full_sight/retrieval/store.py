"""Passage store: multilingual dense retrieval over documents and transcript.

A single index holds both, because an in-meeting question may be answered by an
uploaded brief, by something already said, or by neither — and the third case
must be detectable (proposal §2: "or stating that the answer is unavailable").

Cross-lingual retrieval matters here: the question may be Arabic and the
supporting passage English. multilingual-e5 places both in one space, so no
query translation step is needed.
"""

from __future__ import annotations

import json
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..config import settings
from ..device import torch_device
from ..model_cache import local_model_path
from ..types import Passage, RetrievedPassage
from .chunking import chunk_units
from ..utils import detect_language
from .keyword import KeywordIndex

RRF_K = 60
"""Reciprocal-rank-fusion constant; 60 is the value from Cormack et al. (2009)
and the usual default. Larger values flatten the advantage of top ranks."""


@lru_cache(maxsize=2)
def get_embedder(model_name: str | None = None):
    """Load the sentence encoder once per process."""
    from sentence_transformers import SentenceTransformer

    name = model_name or settings.embedding_model
    return SentenceTransformer(local_model_path(name), device=torch_device(), local_files_only=True)


class PassageStore:
    """Flat cosine-similarity index.

    Exact search over a few thousand chunks costs well under a millisecond on
    this hardware, so an ANN index would add a dependency and a recall caveat
    while saving nothing measurable.
    """

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.embedding_model
        self._passages: list[Passage] = []
        self._matrix: np.ndarray | None = None
        self._by_id: dict[str, Passage] = {}
        self._keywords: KeywordIndex | None = None
        """Built lazily on the first hybrid search, rebuilt after any change."""
        self._groups: np.ndarray | None = None
        """Language group code per passage, for centring; rebuilt after any change."""
        self._lock = threading.RLock()

    # -- e5 requires these prefixes; omitting them measurably degrades recall --
    @staticmethod
    def _doc_text(p: Passage) -> str:
        return f"passage: {p.text}"

    @staticmethod
    def _query_text(q: str) -> str:
        return f"query: {q}"

    def __len__(self) -> int:
        return len(self._passages)

    @property
    def passages(self) -> list[Passage]:
        return list(self._passages)

    def _encode(self, texts: list[str]) -> np.ndarray:
        model = get_embedder(self.model_name)
        vecs = model.encode(
            texts, batch_size=32, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def add(self, passages: list[Passage], pre_chunked: bool = False) -> int:
        """Add passages, chunking first unless already chunked. Returns count added."""
        if not passages:
            return 0
        chunks = passages if pre_chunked else chunk_units(passages)
        with self._lock:
            new = [c for c in chunks if c.id not in self._by_id]
            if not new:
                return 0
            vecs = self._encode([self._doc_text(c) for c in new])
            self._matrix = vecs if self._matrix is None else np.vstack([self._matrix, vecs])
            self._passages.extend(new)
            for c in new:
                self._by_id[c.id] = c
            self._keywords = None
            self._groups = None
            return len(new)

    def add_transcript_segment(self, segment) -> int:  # noqa: ANN001
        """Index a committed transcript segment so it becomes answerable.

        Very short segments are skipped: they retrieve noisily and cite nothing
        useful.
        """
        if len(segment.text.strip()) < 25:
            return 0
        return self.add([segment.to_passage()], pre_chunked=True)

    def get(self, passage_id: str) -> Passage | None:
        return self._by_id.get(passage_id)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
        kinds: tuple[str, ...] | None = None,
        hybrid: bool | None = None,
    ) -> list[RetrievedPassage]:
        top_k = top_k or settings.retrieval_top_k
        centre = settings.retrieval_language_centering
        min_score = settings.retrieval_min_score if min_score is None else min_score
        hybrid = settings.retrieval_hybrid if hybrid is None else hybrid

        with self._lock:
            if self._matrix is None or not self._passages:
                return []
            matrix, passages = self._matrix, list(self._passages)
            if hybrid and self._keywords is None:
                self._keywords = KeywordIndex([p.text for p in passages])
            keywords = self._keywords
            if centre and self._groups is None:
                self._groups = self._language_groups(passages)
            groups = self._groups

        qv = self._encode([self._query_text(query)])[0]
        scores = matrix @ qv
        rank_by = (
            self._centre(scores, groups)
            if centre and groups is not None and len(groups) == len(passages)
            else scores
        )

        if hybrid and keywords is not None and keywords.size == len(passages):
            return self._fuse(query, scores, rank_by, passages, keywords, top_k, min_score, kinds)

        out: list[RetrievedPassage] = []
        for i in np.argsort(-rank_by, kind="stable"):
            if len(out) >= top_k:
                break
            p = passages[i]
            if kinds and p.kind not in kinds:
                continue
            s = float(scores[i])
            if s < min_score:
                # Admission is by raw cosine; the ranking order is not.
                continue
            out.append(RetrievedPassage(passage=p, score=s))
        return out

    @staticmethod
    def _language_groups(passages: list[Passage]) -> np.ndarray:
        """0 = Arabic, 1 = English, 2 = code-switched (mixed), by script."""
        codes = {"ar": 0, "en": 1, "mixed": 2}
        out = np.empty(len(passages), dtype=np.int8)
        for i, p in enumerate(passages):
            lang = p.language if p.language in codes else detect_language(p.text)
            out[i] = codes.get(lang, 1)
        return out

    @staticmethod
    def _centre(scores: np.ndarray, groups: np.ndarray) -> np.ndarray:
        """Subtract each language group's mean score from its passages.

        The encoder adds a same-language bonus that is larger than the gap
        between a relevant and an irrelevant passage, so an Arabic question
        ranks every Arabic passage above the English one that answers it.
        Centring compares each passage with its own language's baseline
        instead. With one language present it changes nothing (a constant
        shift keeps the order).
        """
        out = scores.copy()
        for g in np.unique(groups):
            mask = groups == g
            out[mask] -= scores[mask].mean()
        return out

    @staticmethod
    def _fuse(
        query: str,
        scores: np.ndarray,
        rank_by: np.ndarray,
        passages: list[Passage],
        keywords: KeywordIndex,
        top_k: int,
        min_score: float,
        kinds: tuple[str, ...] | None,
    ) -> list[RetrievedPassage]:
        """Reciprocal-rank fusion of dense and keyword rankings.

        Embeddings blur exact strings — a project code, an amount, an Arabic
        name — that keyword matching catches. Admission keeps the decline path
        honest: a passage enters on the dense side only above `min_score`, and on
        the keyword side only if it matches most of the query's rare terms
        (KeywordIndex.coverage), so a question about something absent still
        retrieves nothing. The reported score stays the cosine similarity.
        """
        allowed = [i for i, p in enumerate(passages) if not kinds or p.kind in kinds]
        dense = [i for i in sorted(allowed, key=lambda i: -rank_by[i]) if scores[i] >= min_score]
        bm25 = keywords.scores(query)
        lexical = [
            i for i in sorted(allowed, key=lambda i: -bm25[i])
            if bm25[i] > 0 and keywords.coverage(query, i) >= settings.retrieval_keyword_coverage
        ]
        fused: dict[int, float] = {}
        for ranking in (dense, lexical):
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
        order = sorted(fused, key=lambda i: -fused[i])[:top_k]
        return [RetrievedPassage(passage=passages[i], score=float(scores[i])) for i in order]

    # ---------------- persistence ----------------

    def save(self, directory: str | Path | None = None) -> Path:
        directory = Path(directory or settings.index_dir)
        directory.mkdir(parents=True, exist_ok=True)
        with self._lock:
            if self._matrix is not None:
                np.save(directory / "embeddings.npy", self._matrix)
            (directory / "passages.jsonl").write_text(
                "\n".join(
                    json.dumps(
                        {
                            "id": p.id, "text": p.text, "source": p.source,
                            "locator": p.locator, "kind": p.kind,
                            "language": p.language, "ocr": p.ocr,
                            "order": p.order, "meta": p.meta,
                        },
                        ensure_ascii=False,
                    )
                    for p in self._passages
                ),
                encoding="utf-8",
            )
            (directory / "meta.json").write_text(
                json.dumps({"model": self.model_name, "count": len(self._passages)}),
                encoding="utf-8",
            )
        return directory

    @classmethod
    def load(cls, directory: str | Path | None = None) -> PassageStore:
        directory = Path(directory or settings.index_dir)
        meta_path = directory / "meta.json"
        model = settings.embedding_model
        if meta_path.exists():
            model = json.loads(meta_path.read_text()).get("model", model)

        store = cls(model_name=model)
        jsonl = directory / "passages.jsonl"
        npy = directory / "embeddings.npy"
        if not jsonl.exists() or not npy.exists():
            return store

        passages = [
            Passage(**json.loads(line))
            for line in jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        matrix = np.load(npy)
        if len(passages) != len(matrix):
            # Refuse a half-written index rather than return misaligned citations.
            return store
        store._passages = passages
        store._matrix = matrix.astype(np.float32)
        store._by_id = {p.id: p for p in passages}
        store._keywords = None
        store._groups = None
        return store

    def clear(self) -> None:
        with self._lock:
            self._passages.clear()
            self._by_id.clear()
            self._matrix = None
            self._keywords = None
            self._groups = None
