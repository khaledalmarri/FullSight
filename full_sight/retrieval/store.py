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
from ..model_cache import local_model_path
from ..types import Passage, RetrievedPassage
from .chunking import chunk_units


@lru_cache(maxsize=2)
def get_embedder(model_name: str | None = None):
    """Load the sentence encoder once per process."""
    from sentence_transformers import SentenceTransformer

    name = model_name or settings.embedding_model
    device = "mps" if _mps_available() else "cpu"
    return SentenceTransformer(local_model_path(name), device=device, local_files_only=True)


def _mps_available() -> bool:
    try:
        import torch

        return torch.backends.mps.is_available()
    except Exception:
        return False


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
    ) -> list[RetrievedPassage]:
        top_k = top_k or settings.retrieval_top_k
        min_score = settings.retrieval_min_score if min_score is None else min_score

        with self._lock:
            if self._matrix is None or not self._passages:
                return []
            matrix, passages = self._matrix, list(self._passages)

        qv = self._encode([self._query_text(query)])[0]
        scores = matrix @ qv

        idx = np.argsort(-scores)
        out: list[RetrievedPassage] = []
        for i in idx:
            if len(out) >= top_k:
                break
            p = passages[i]
            if kinds and p.kind not in kinds:
                continue
            s = float(scores[i])
            if s < min_score:
                break
            out.append(RetrievedPassage(passage=p, score=s))
        return out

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
        return store

    def clear(self) -> None:
        with self._lock:
            self._passages.clear()
            self._by_id.clear()
            self._matrix = None
