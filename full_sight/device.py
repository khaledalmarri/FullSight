"""Which accelerator this machine has, and which backends that implies.

The project runs on two machines: an Apple-silicon Mac (Metal, MLX) and a
Windows/Linux PC with an NVIDIA GPU (CUDA). Every module that places weights asks
here instead of testing for one vendor, so a checkpoint trained on one machine
loads on the other without code changes.
"""

from __future__ import annotations

import importlib.util
import platform
import sys
from functools import lru_cache


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


@lru_cache(maxsize=1)
def torch_device() -> str:
    """'cuda', 'mps' or 'cpu' — the best torch device present."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def inference_dtype(device: str | None = None):  # noqa: ANN201
    """Half precision on a GPU, float32 on CPU (where float16 is slower, not faster)."""
    import torch

    device = device or torch_device()
    return torch.float16 if device in ("cuda", "mps") else torch.float32


def empty_cache() -> None:
    """Return freed accelerator memory to the driver after unloading a model."""
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def resolve_asr_backend(requested: str) -> str:
    """Turn 'auto' into the fastest installed ASR runtime for this machine.

    mlx on Apple silicon; faster-whisper (CTranslate2) when installed, which is
    the fast path on CUDA and still has word timings on CPU; transformers otherwise.
    """
    if requested != "auto":
        return requested
    if is_apple_silicon() and _has_module("mlx_whisper"):
        return "mlx"
    if _has_module("faster_whisper"):
        return "faster_whisper"
    return "transformers"


def resolve_llm_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    if is_apple_silicon() and _has_module("mlx_lm"):
        return "mlx"
    return "transformers"


def resolve_tts_backend(requested: str) -> str:
    """macOS `say` on a Mac; the local voice-cloning model elsewhere."""
    if requested != "auto":
        return requested
    return "say" if sys.platform == "darwin" else "chatterbox"


def peak_rss_bytes() -> int | None:
    """Peak resident memory of this process, or None where it cannot be read."""
    try:
        import resource  # POSIX only
    except ImportError:
        try:
            import psutil

            info = psutil.Process().memory_info()
            return int(getattr(info, "peak_wset", info.rss))
        except Exception:
            return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux kilobytes.
    return int(peak if sys.platform == "darwin" else peak * 1024)
