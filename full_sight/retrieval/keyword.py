"""BM25 keyword index for Arabic and English passages.

Dense retrieval finds paraphrases but blurs exact strings: "ICV", "AED 14m",
"منصة تم". BM25 catches those. Tokens get the same orthographic normalisation as
scoring (alef/ya/ta-marbuta, diacritics) plus removal of the Arabic article and
attached conjunctions, so "والميزانية" matches "ميزانية".
"""

from __future__ import annotations

import math
import re
from collections import Counter

from ..utils import normalise_arabic

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*|[ء-ي]+")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_AR_PREFIXES = ("وال", "بال", "فال", "كال", "لل", "ال")
_STOP = {
    # English
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does", "for",
    "from", "has", "have", "how", "i", "in", "is", "it", "its", "of", "on", "or", "our",
    "that", "the", "their", "there", "this", "to", "was", "we", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "you", "your", "about", "any",
    # Arabic, after normalisation
    "في", "من", "علي", "الي", "عن", "مع", "هذا", "هذه", "ذلك", "تلك", "التي", "الذي",
    "هل", "ما", "ماذا", "متي", "اين", "كيف", "كم", "لماذا", "هو", "هي", "هم", "او", "ان",
    "كان", "كانت", "تم", "قد", "لا", "لم", "لن", "شو", "وش", "ايش", "عشان",
}


def tokenize(text: str) -> list[str]:
    text = normalise_arabic(text.translate(_DIGITS).lower())
    out: list[str] = []
    for tok in _TOKEN.findall(text):
        if tok[0] >= "ء":
            for prefix in _AR_PREFIXES:
                if tok.startswith(prefix) and len(tok) - len(prefix) >= 2:
                    tok = tok[len(prefix):]
                    break
            else:
                # A leading conjunction on a long word: "وميزانية".
                if tok[0] in "وف" and len(tok) >= 5:
                    tok = tok[1:]
        if tok not in _STOP and len(tok) > 1:
            out.append(tok)
    return out


class KeywordIndex:
    """Okapi BM25 over a fixed list of texts (rebuilt when the store changes)."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._tf: list[Counter[str]] = [Counter(tokenize(t)) for t in texts]
        self._len = [sum(c.values()) for c in self._tf]
        self.size = len(texts)
        self._avg = (sum(self._len) / self.size) if self.size else 0.0
        df: Counter[str] = Counter()
        for c in self._tf:
            df.update(c.keys())
        self._idf = {
            t: math.log(1 + (self.size - n + 0.5) / (n + 0.5)) for t, n in df.items()
        }

    def idf(self, term: str) -> float:
        # An unseen term is maximally rare; it can only lower coverage.
        return self._idf.get(term, math.log(1 + (self.size + 0.5) / 0.5))

    def scores(self, query: str) -> list[float]:
        terms = set(tokenize(query))
        out = [0.0] * self.size
        if not terms or not self.size:
            return out
        for i, tf in enumerate(self._tf):
            norm = self.k1 * (1 - self.b + self.b * self._len[i] / (self._avg or 1))
            s = 0.0
            for t in terms:
                f = tf.get(t)
                if f:
                    s += self.idf(t) * f * (self.k1 + 1) / (f + norm)
            out[i] = s
        return out

    def coverage(self, query: str, i: int) -> float:
        """Share of the query's IDF mass passage `i` contains. A passage that
        merely shares one common word scores low; one naming the query's rare
        terms scores high."""
        terms = set(tokenize(query))
        total = sum(self.idf(t) for t in terms)
        if not total:
            return 0.0
        return sum(self.idf(t) for t in terms if t in self._tf[i]) / total
