"""Small shared helpers: language heuristics, Arabic normalisation, JSON repair."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from .types import Language

_ARABIC = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
_LATIN = re.compile(r"[A-Za-z]")


def normalise_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def detect_language(text: str, mixed_ratio: float = 0.15) -> Language:
    """Script-based language guess.

    Deliberately script-based, not model-based: it runs on every segment in the
    hot path, and the distinction that matters downstream is Arabic vs Latin
    script plus "there is a meaningful amount of both" (code-switching), which
    counting characters answers exactly.
    """
    ar = len(_ARABIC.findall(text))
    la = len(_LATIN.findall(text))
    total = ar + la
    if total == 0:
        return "unknown"
    ar_share = ar / total
    if mixed_ratio < ar_share < 1 - mixed_ratio:
        return "mixed"
    return "ar" if ar_share >= 0.5 else "en"


_DIACRITICS = re.compile(r"[ً-ٰٟۖ-ۭ]")


def normalise_arabic(text: str, strip_diacritics: bool = True) -> str:
    """Orthographic normalisation for Arabic scoring.

    Alef/ya/ta-marbuta variants and diacritics are inconsistently produced by
    both ASR and human annotators, so scoring raw strings would measure
    orthographic convention rather than recognition. Applied to hypothesis and
    reference alike; see full_sight.eval.metrics.
    """
    text = unicodedata.normalize("NFKC", text)
    if strip_diacritics:
        text = _DIACRITICS.sub("", text)
    text = re.sub(r"ـ+", "", text)                  # tatweel
    text = re.sub(r"[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[ؤئ]", "ء", text)
    return normalise_whitespace(text)


# Line-start glitches the quantised Gemma makes in long JSON, all seen on real
# meetings, each of which used to empty the whole summary:
#   a lone stray word:          ` enough",`  /  ` enough`
#   junk before the indent:     `s    "Strategies …",`
#   a word in place of the quote: `يكتشف إمكانية التوسع",`
_STRAY_LINE = re.compile(r'^[ \t]*(?!(?:true|false|null)\b)[A-Za-z]+"?,?[ \t]*$\n?', re.M)
_JUNK_BEFORE_QUOTE = re.compile(r'^[^\s"{}\[\],:]+(?=[ \t]+")', re.M)
_UNOPENED_STRING = re.compile(r'^([ \t]*)([^\s"{}\[\]\d\-][^"\n]*)"(,?)[ \t]*$', re.M)
_TRAILING_COMMA = re.compile(r",(\s*[\]}])")


def _repair_json_lines(raw: str) -> str:
    text = _STRAY_LINE.sub("", raw)
    text = _JUNK_BEFORE_QUOTE.sub("", text)
    text = _UNOPENED_STRING.sub(r'\1"\2"\3', text)
    return _TRAILING_COMMA.sub(r"\1", text)


def extract_json(raw: str) -> Any:
    """Pull the first JSON value out of an LLM reply, repairing line glitches.

    Repair runs only when the reply does not parse as is, so valid JSON is never
    touched. It also runs when an object was broken and only an inner list
    could be recovered: returning that list would silently lose the object.
    """
    try:
        result = _extract_json(raw)
    except ValueError:
        result = None
    if result is not None and not _lost_outer_object(raw, result):
        return result
    repaired = _repair_json_lines(raw or "")
    if repaired != raw:
        try:
            return _extract_json(repaired)
        except ValueError:
            pass
    if result is not None:
        return result
    raise ValueError(f"no JSON found in response: {(raw or '')[:200]!r}")


def _lost_outer_object(raw: str, result: Any) -> bool:
    """True when the reply opens with an object but only a list came back."""
    if not isinstance(result, list):
        return False
    brace, bracket = raw.find("{"), raw.find("[")
    return brace != -1 and (bracket == -1 or brace < bracket)


def _extract_json(raw: str) -> Any:
    """Pull the first JSON value out of an LLM reply.

    Small instruction models wrap JSON in prose or fences even when told not to,
    and a failed parse would silently drop a whole agenda, so this recovers the
    outermost balanced object/array rather than trusting the format.
    """
    if not raw:
        raise ValueError("empty LLM response")

    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        if start == -1:
            continue
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
    raise ValueError(f"no JSON found in response: {raw[:200]!r}")


def as_list(value: Any) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def truncate(text: str, max_chars: int, marker: str = " …") -> str:
    if len(text) <= max_chars:
        return text
    cut = text[: max_chars - len(marker)]
    space = cut.rfind(" ")
    if space > max_chars * 0.6:
        cut = cut[:space]
    return cut + marker


def dtype_kwarg(dtype) -> dict:  # noqa: ANN001
    """The dtype keyword `from_pretrained` expects, across transformers versions.

    v5 renamed `torch_dtype` to `dtype`. Passing the wrong one either warns or
    silently loads in float32, which on MPS roughly doubles memory and latency —
    so the name is resolved from the installed version rather than assumed.
    """
    try:
        from transformers import __version__ as tv

        major = int(tv.split(".")[0])
    except Exception:
        major = 4
    return {"dtype": dtype} if major >= 5 else {"torch_dtype": dtype}
