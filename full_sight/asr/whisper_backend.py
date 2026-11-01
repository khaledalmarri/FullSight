"""Whisper inference behind one interface, with two backends.

The experiment compares an unmodified Whisper Small against an Emirati-adapted
one (proposal §2). Those two want different runtimes:

  mlx          : Metal-accelerated, several times faster than torch on this
                 machine, but consumes converted MLX weights -> the baseline.
  transformers : the runtime a local fine-tune actually produces -> the adapted
                 arm, and a same-runtime baseline when a like-for-like speed
                 comparison is the point.

`load_asr(condition)` resolves the pair from config so the rest of the system
never branches on it, and `ASRResult.condition` travels with every transcript so
results cannot be attributed to the wrong arm.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import settings
from ..model_cache import local_model_path
from ..utils import detect_language, dtype_kwarg

_LOAD_LOCK = threading.Lock()
_CACHE: dict[str, WhisperASR] = {}


@dataclass
class ASRResult:
    text: str
    language: str
    segments: list[dict[str, Any]] = field(default_factory=list)
    avg_logprob: float | None = None
    condition: str = "baseline"
    model_id: str = ""

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


class WhisperASR:
    """Thin, thread-safe wrapper. Weights load on first use, not at import."""

    def __init__(self, model_id: str, backend: str, condition: str = "baseline") -> None:
        self.model_id = model_id
        self.backend = backend
        self.condition = condition
        self._model = None
        self._processor = None
        self._lock = threading.Lock()

    # ---------------- loading ----------------

    def load(self) -> None:
        """Warm the model so the first utterance is not charged for the load."""
        if self.backend == "mlx":
            # mlx_whisper takes a repo path per call and caches internally.
            self._ensure_mlx()
        elif self._model is None:
            self._load_transformers()

    def _ensure_mlx(self) -> None:
        try:
            import mlx_whisper  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "asr_backend='mlx' needs mlx-whisper: "
                "pip install -r requirements-apple.txt"
            ) from exc
        self._model = "mlx"

    def _load_transformers(self) -> None:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        # float16 on MPS roughly halves memory and latency; Whisper is robust to
        # it. CPU stays float32 because float16 there is slower, not faster.
        dtype = torch.float16 if device == "mps" else torch.float32

        self._processor = WhisperProcessor.from_pretrained(
            local_model_path(self.model_id), local_files_only=True
        )
        model = WhisperForConditionalGeneration.from_pretrained(
            local_model_path(self.model_id), local_files_only=True, **dtype_kwarg(dtype)
        )
        model.to(device).eval()
        self._model = model
        self._device = device
        self._dtype = dtype
        tok = self._processor.tokenizer
        # large-v3 renamed <|nocaptions|> to <|nospeech|>; older checkpoints use the former.
        self._sot_id = tok.convert_tokens_to_ids("<|startoftranscript|>")
        self._no_speech_id = next(
            (i for i in (tok.convert_tokens_to_ids(t) for t in ("<|nospeech|>", "<|nocaptions|>"))
             if i is not None and i != tok.unk_token_id),
            None,
        )
        self._lang_ids = {
            lang: i for lang in settings.asr_allowed_languages
            if (i := tok.convert_tokens_to_ids(f"<|{lang}|>")) not in (None, tok.unk_token_id)
        }

    def unload(self) -> None:
        """Free the weights. Needed when running models sequentially in 36 GB."""
        with self._lock:
            self._model = None
            self._processor = None
        try:
            import gc

            import torch

            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass

    # ---------------- inference ----------------

    def transcribe(
        self,
        audio: np.ndarray,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> ASRResult:
        """Transcribe mono 16 kHz float32 audio.

        `language=None` lets Whisper decide, which is what code-switched speech
        needs; `initial_prompt` carries recent context so terminology and script
        stay consistent across windows.
        """
        if audio.size == 0:
            return ASRResult("", "unknown", condition=self.condition, model_id=self.model_id)

        language = language if language is not None else settings.asr_language
        with self._lock:
            if self.backend == "mlx":
                return self._transcribe_mlx(audio, language, initial_prompt)
            return self._transcribe_transformers(audio, language, initial_prompt)

    def _transcribe_mlx(
        self, audio: np.ndarray, language: str | None, initial_prompt: str | None
    ) -> ASRResult:
        import mlx_whisper

        self._ensure_mlx()
        out = mlx_whisper.transcribe(
            audio.astype(np.float32),
            path_or_hf_repo=local_model_path(self.model_id),
            language=language,
            # Explicit: without it an English context prompt makes Whisper
            # *translate* Arabic speech instead of transcribing it, which silently
            # destroys the code-switching the project is measuring.
            task="transcribe",
            initial_prompt=initial_prompt,
            condition_on_previous_text=False,  # avoids loop-on-silence drift
            # Word timings are what the streaming commit rule aligns on.
            word_timestamps=True,
            temperature=0.0,
            verbose=None,
        )
        segs = out.get("segments", []) or []
        logprobs = [s["avg_logprob"] for s in segs if s.get("avg_logprob") is not None]
        text = (out.get("text") or "").strip()
        return ASRResult(
            text=text,
            language=out.get("language") or detect_language(text),
            segments=[
                {"start": s.get("start", 0.0), "end": s.get("end", 0.0),
                 "text": (s.get("text") or "").strip(),
                 "avg_logprob": s.get("avg_logprob"),
                 "no_speech_prob": s.get("no_speech_prob"),
                 "words": s.get("words")}
                for s in segs
            ],
            avg_logprob=float(np.mean(logprobs)) if logprobs else None,
            condition=self.condition,
            model_id=self.model_id,
        )

    def _transcribe_transformers(
        self, audio: np.ndarray, language: str | None, initial_prompt: str | None = None
    ) -> ASRResult:
        import torch

        if self._model is None or isinstance(self._model, str):
            self._load_transformers()

        inputs = self._processor(
            audio.astype(np.float32),
            sampling_rate=settings.sample_rate,
            return_tensors="pt",
        )
        features = inputs.input_features.to(self._device, dtype=self._dtype)
        kwargs: dict[str, Any] = {
            "max_length": 448,
            "num_beams": 1,
            # We only need token IDs. Returning the encoder-decoder cache hits
            # a Transformers 5.17 MPS deferred-stop bug (cache has no .layers).
            "return_dict_in_generate": False,
            "output_scores": False,
        }
        # Always pin the task; see the note on the mlx path above.
        kwargs["task"] = "transcribe"
        if initial_prompt:
            # Whisper's previous-text slot: biases spelling of names and terms.
            kwargs["prompt_ids"] = torch.tensor(
                self._processor.get_prompt_ids(initial_prompt), device=self._device)

        with torch.no_grad():
            # Encode once and share it: the probe and the decode both need it,
            # and the encoder is most of large-v3's cost.
            encoded = self._model.get_encoder()(features)
            no_speech, detected = self._probe(encoded)
            if language or detected:
                kwargs["language"] = language or detected
            out = self._model.generate(encoder_outputs=encoded, **kwargs)

        ids = out.sequences if hasattr(out, "sequences") else out
        text = self._processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        if initial_prompt and text.startswith(initial_prompt.strip()):
            # Some transformers versions return the prompt ahead of the transcript.
            text = text[len(initial_prompt.strip()):].strip()

        score = None
        if getattr(out, "sequences_scores", None) is not None:
            score = float(out.sequences_scores[0])

        return ASRResult(
            text=text,
            language=language or detect_language(text),
            # No word timings on this path: the streaming rule falls back to
            # segment-granularity agreement (see asr/streaming.py).
            segments=[{"start": 0.0, "end": len(audio) / settings.sample_rate,
                       "text": text, "avg_logprob": score,
                       "no_speech_prob": no_speech, "words": None}],
            avg_logprob=score,
            condition=self.condition,
            model_id=self.model_id,
        )

    def _probe(self, encoded: Any) -> tuple[float | None, str | None]:
        """One decoder step after <|startoftranscript|>: Whisper's silence score
        and its language guess, restricted to `asr_allowed_languages`.

        The mlx path gets the silence score for free; without it the
        hallucination filter on this path is reduced to a phrase blocklist.
        """
        import torch

        sot = torch.tensor([[self._sot_id]], device=self._device)
        probs = self._model(encoder_outputs=encoded, decoder_input_ids=sot).logits[0, -1].float().softmax(-1)
        no_speech = float(probs[self._no_speech_id]) if self._no_speech_id is not None else None
        language = max(self._lang_ids, key=lambda k: float(probs[self._lang_ids[k]])) if self._lang_ids else None
        return no_speech, language

    def transcribe_file(self, path: str | Path, language: str | None = None) -> ASRResult:
        from ..audio.sources import decode_to_pcm

        return self.transcribe(decode_to_pcm(path), language=language)


def _is_local(model_id: str) -> bool:
    return Path(model_id).exists()


def resolve_model_id(condition: str, backend: str) -> str:
    """Map (experimental arm, runtime) to concrete weights."""
    if condition == "adapted":
        if not settings.asr_model_adapted:
            raise ValueError(
                "asr_condition='adapted' but FULL_SIGHT_ASR_MODEL_ADAPTED is unset. "
                "Train one with: python -m full_sight.finetune.train_whisper"
            )
        path = Path(settings.asr_model_adapted)
        if not path.exists():
            raise FileNotFoundError(f"adapted checkpoint not found: {path}")
        return str(path)
    return settings.asr_model_baseline if backend == "mlx" else settings.asr_model_baseline_hf


def load_asr(condition: str | None = None, backend: str | None = None) -> WhisperASR:
    """Get the ASR for an experimental arm, cached per (model, backend)."""
    condition = condition or settings.asr_condition
    backend = backend or settings.asr_backend
    # A local fine-tune has no MLX conversion, so it must run on transformers.
    if condition == "adapted":
        backend = "transformers"

    model_id = resolve_model_id(condition, backend)
    key = f"{backend}:{model_id}"
    with _LOAD_LOCK:
        if key not in _CACHE:
            _CACHE[key] = WhisperASR(model_id, backend, condition)
        return _CACHE[key]


def unload_all() -> None:
    with _LOAD_LOCK:
        for m in _CACHE.values():
            m.unload()
        _CACHE.clear()
