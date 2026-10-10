"""Local LLM inference: MLX, Transformers, or a loopback vLLM service.

Qwen3-4B-Instruct at 4-bit runs comfortably on 36 GB alongside Whisper, which is
the constraint the proposal sets (§2). MLX is the default because Metal
quantised inference is several times faster than torch here; the transformers
path exists so the same prompts can be run unquantised when a quantisation
effect is suspected.

`sequential_models` honours the memory budget: with it set, asking for the LLM
evicts the ASR weights first, and vice versa.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from urllib.parse import urlparse

from ..config import settings
from ..model_cache import local_model_path
from ..utils import dtype_kwarg

log = logging.getLogger(__name__)

_LOCK = threading.RLock()
_INSTANCE: LLM | None = None


@dataclass
class Message:
    role: str
    content: str


class LLM:
    def __init__(self, model_id: str, backend: str) -> None:
        self.model_id = model_id
        self.backend = backend
        self._model = None
        self._tokenizer = None
        self._lock = threading.RLock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    # ---------------- loading ----------------

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            if settings.sequential_models and self.backend != "vllm":
                self._evict_asr()
            if self.backend == "vllm":
                self._load_vllm()
            elif self.backend == "mlx":
                self._load_mlx()
            else:
                self._load_transformers()

    @staticmethod
    def _evict_asr() -> None:
        """Release speech weights before taking the LLM's share of memory."""
        try:
            from ..asr.whisper_backend import unload_all

            unload_all()
        except Exception:
            log.debug("no ASR to evict", exc_info=True)

    def _load_mlx(self) -> None:
        try:
            from mlx_lm import load
        except ImportError as exc:
            raise RuntimeError(
                "llm_backend='mlx' needs mlx-lm: pip install -r requirements-apple.txt"
            ) from exc
        log.info("loading LLM (mlx): %s", self.model_id)
        self._model, self._tokenizer = load(local_model_path(self.model_id))

    def _vllm_request(self, method: str, path: str, **kwargs) -> dict:
        import httpx

        base = settings.llm_vllm_url.rstrip("/")
        if urlparse(base).hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("vLLM must use a loopback URL; meeting content stays on this machine")
        try:
            response = httpx.request(method, base + path, timeout=settings.llm_vllm_timeout,
                                     trust_env=False, **kwargs)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError("Local Qwen/vLLM service unavailable. Start scripts/serve_qwen_vllm.sh") from exc
        return response.json()

    def _load_vllm(self) -> None:
        available = self._vllm_request("GET", "/models")
        if self.model_id not in {model["id"] for model in available.get("data", [])}:
            raise RuntimeError(f"Qwen model {self.model_id!r} is not served by local vLLM")
        self._model = "vllm-service"

    def _chat_vllm(self, msgs: list[dict], max_tokens: int, temperature: float) -> str:
        result = self._vllm_request("POST", "/chat/completions", json={
            "model": self.model_id, "messages": msgs, "max_tokens": max_tokens,
            "temperature": temperature, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        text = result["choices"][0]["message"].get("content")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Local Qwen/vLLM returned no answer text")
        return text.strip()

    def _load_transformers(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        log.info("loading LLM (transformers/%s): %s", device, self.model_id)
        self._tokenizer = AutoTokenizer.from_pretrained(local_model_path(self.model_id), local_files_only=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            local_model_path(self.model_id), local_files_only=True,
            **dtype_kwarg(torch.bfloat16 if device == "mps" else torch.float32),
        ).to(device).eval()
        self._device = device

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._tokenizer = None
        try:
            import gc

            import torch

            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass

    # ---------------- generation ----------------

    def chat(
        self,
        messages: list[Message] | list[dict],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        self.load()
        max_tokens = max_tokens or settings.llm_max_tokens
        temperature = settings.llm_temperature if temperature is None else temperature
        msgs = [
            m if isinstance(m, dict) else {"role": m.role, "content": m.content}
            for m in messages
        ]
        with self._lock:
            if self.backend == "vllm":
                return self._chat_vllm(msgs, max_tokens, temperature)
            if self.backend == "mlx":
                return self._chat_mlx(msgs, max_tokens, temperature)
            return self._chat_transformers(msgs, max_tokens, temperature)

    def _prompt_text(self, msgs: list[dict]) -> str:
        # Qwen3 ships a thinking mode; these tasks want the answer, not a
        # reasoning trace that would blow the token budget and confuse parsing.
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        try:
            return self._tokenizer.apply_chat_template(
                msgs, enable_thinking=False, **kwargs
            )
        except TypeError:
            return self._tokenizer.apply_chat_template(msgs, **kwargs)

    def _chat_mlx(self, msgs: list[dict], max_tokens: int, temperature: float) -> str:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        prompt = self._prompt_text(msgs)
        return generate(
            self._model,
            self._tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=make_sampler(temp=temperature),
            verbose=False,
        ).strip()

    def _chat_transformers(self, msgs: list[dict], max_tokens: int, temperature: float) -> str:
        import torch

        prompt = self._prompt_text(msgs)
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._device)
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                pad_token_id=self._tokenizer.eos_token_id,
            )
        gen = out[0][inputs.input_ids.shape[-1] :]
        return self._tokenizer.decode(gen, skip_special_tokens=True).strip()


def load_llm() -> LLM:
    global _INSTANCE
    with _LOCK:
        if _INSTANCE is None:
            model_id = settings.llm_vllm_model if settings.llm_backend == "vllm" else (
                settings.llm_model if settings.llm_backend == "mlx" else settings.llm_model_hf)
            _INSTANCE = LLM(model_id, settings.llm_backend)
        return _INSTANCE


def unload_llm() -> None:
    global _INSTANCE
    with _LOCK:
        if _INSTANCE is not None:
            _INSTANCE.unload()
