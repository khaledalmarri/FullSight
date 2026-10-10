"""Chunking that preserves locators.

Splitting is sentence-aware in both scripts, because a chunk that ends
mid-sentence retrieves badly and cites confusingly. A unit that is already
small stays whole, so "slide 7" keeps meaning slide 7.
"""

from __future__ import annotations

import re

from ..config import settings
from ..types import Passage

# Arabic full stop/question mark as well as Latin, plus newline runs.
_SENT_END = re.compile(r"(?<=[.!?؟।۔])\s+|\n{2,}")


def _approx_tokens(text: str) -> int:
    """Cheap length proxy.

    A real tokenizer here would mean loading one per chunking call; the ratio
    only needs to be stable, and Arabic runs ~2.5 chars/token against ~4 for
    English, so we take the conservative figure.
    """
    return max(1, int(len(text) / 3.2))


def _sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_END.split(text) if p and p.strip()]
    return parts or [text.strip()]


def _split_unit(unit: Passage, max_tokens: int, overlap: int) -> list[Passage]:
    """Split one oversized unit into overlapping chunks."""
    chunks: list[Passage] = []
    buf: list[str] = []
    buf_tokens = 0

    def emit() -> None:
        nonlocal buf, buf_tokens
        if not buf:
            return
        part = len(chunks) + 1
        chunks.append(
            Passage(
                id=f"{unit.id}#{part}",
                text=" ".join(buf).strip(),
                source=unit.source,
                locator=unit.locator,
                kind=unit.kind,
                language=unit.language,
                ocr=unit.ocr,
                order=unit.order,
                meta={**unit.meta, "part": part},
            )
        )
        buf, buf_tokens = [], 0

    for sent in _sentences(unit.text):
        sent_tokens = _approx_tokens(sent)
        if buf and buf_tokens + sent_tokens > max_tokens:
            # Carry a tail of the chunk just emitted, so a fact spanning the
            # boundary is still retrievable from one chunk.
            tail, tail_tokens = [], 0
            for prior in reversed(buf):
                t = _approx_tokens(prior)
                if tail_tokens + t > overlap:
                    break
                tail.insert(0, prior)
                tail_tokens += t
            emit()
            buf, buf_tokens = tail, tail_tokens
        buf.append(sent)
        buf_tokens += sent_tokens
    emit()
    return chunks


def chunk_units(units: list[Passage]) -> list[Passage]:
    """Turn extraction units into retrieval chunks.

    A unit that already fits passes through whole, so "slide 7" keeps meaning
    slide 7. Chunk ids extend the unit id with `#n`, so a citation always
    resolves back to the page or slide it came from.
    """
    max_tokens = settings.chunk_tokens
    overlap = settings.chunk_overlap_tokens

    chunks: list[Passage] = []
    for unit in units:
        if _approx_tokens(unit.text) <= max_tokens:
            chunks.append(unit)
        else:
            chunks.extend(_split_unit(unit, max_tokens, overlap))
    return chunks
