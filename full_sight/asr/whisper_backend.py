"""Whisper inference behind one interface, with three backends.

The experiment compares an unmodified Whisper Small against an Emirati-adapted
one (proposal §2). Those want different runtimes, and the project runs on both a
Mac and an NVIDIA PC:

  mlx            : Metal-accelerated on Apple silicon, but consumes converted MLX
                   weights -> the baseline on the Mac.
  faster_whisper : CTranslate2, the fast path on an NVIDIA GPU, with word
                   timings; runs the adapted arm once it is converted to
                   <checkpoint>/ct2 (scripts/convert_ct2.py).
  transformers   : the runtime a local fine-tune actually produces -> the adapted
                   arm anywhere (CUDA, MPS or CPU), and a same-runtime baseline
                   when a like-for-like speed comparison is the point.
  cohere         : Cohere Transcribe Arabic, not a Whisper model at all. Its
                   Mixat fine-tune (full_sight.finetune.train_cohere) is the most
                   accurate arm measured; an adapted checkpoint of this type
                   selects the backend by itself. No word timings and no
                   language detection: it decodes with the Arabic prompt, which
                   also keeps English spans in Latin script, unless the meeting
                   pins asr_language='en'.

`load_asr(condition)` resolves the pair from config so the rest of the system
never branches on it, and `ASRResult.condition` travels with every transcript so
results cannot be attributed to the wrong arm.

Language: meetings may be Arabic, English, or both at once. Unless a meeting
pins `asr_language`, each decode detects the language but chooses only among
`asr_allowed_languages`, on every backend — Whisper otherwise labels Gulf Arabic
as Persian or Urdu, or noise as Portuguese, and then transcribes in that language.
"""

from __future__ import annotations

import contextlib
import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import settings
from ..device import empty_cache, inference_dtype, resolve_asr_backend, torch_device
from ..model_cache import local_model_path
from ..utils import detect_language, dtype_kwarg

log = logging.getLogger(__name__)

CT2_SUBDIR = "ct2"
"""Where scripts/convert_ct2.py writes an adapted checkpoint's CTranslate2 copy."""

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
            if self.backend == "faster_whisper":
                self._load_faster_whisper()
            elif self.backend == "cohere":
                self._load_cohere()
            else:
                self._load_transformers()

    def _load_faster_whisper(self) -> None:
        # On Windows, CTranslate2 finds cuBLAS/cuDNN through the DLL directory
        # torch registers on import; without it CUDA decoding fails to load.
        with contextlib.suppress(ImportError):
            import torch  # noqa: F401
        try:
            import ctranslate2
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "asr_backend='faster_whisper' needs faster-whisper: "
                "pip install -r requirements-nvidia.txt"
            ) from exc
        cuda = ctranslate2.get_cuda_device_count() > 0
        self._device = "cuda" if cuda else "cpu"
        # float16 on the GPU; int8 keeps CPU decoding near real time.
        compute_type = "float16" if cuda else "int8"
        log.info("loading ASR (faster-whisper/%s/%s): %s", self._device, compute_type, self.model_id)
        self._model = WhisperModel(
            local_model_path(self.model_id), device=self._device,
            compute_type=compute_type, local_files_only=True,
        )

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
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        device = torch_device()
        # float16 on CUDA/MPS roughly halves memory and latency; Whisper is robust
        # to it. CPU stays float32 because float16 there is slower, not faster.
        dtype = inference_dtype(device)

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

    def _load_cohere(self) -> None:
        from transformers import AutoProcessor, CohereAsrForConditionalGeneration

        device = torch_device()
        dtype = inference_dtype(device)
        log.info("loading ASR (cohere/%s): %s", device, self.model_id)
        path = local_model_path(self.model_id) if _is_local(self.model_id) else self.model_id
        self._processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        model = CohereAsrForConditionalGeneration.from_pretrained(path, local_files_only=True, **dtype_kwarg(dtype))
        model.to(device).eval()
        self._model = model
        self._device = device
        self._dtype = dtype

    def unload(self) -> None:
        """Free the weights. Needed when running models sequentially in 36 GB
        of unified memory or 12 GB of VRAM."""
        with self._lock:
            self._model = None
            self._processor = None
        empty_cache()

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
            if self.backend == "faster_whisper":
                return self._transcribe_faster_whisper(audio, language, initial_prompt)
            if self.backend == "cohere":
                return self._transcribe_cohere(audio, language)
            return self._transcribe_transformers(audio, language, initial_prompt)

    def _transcribe_mlx(
        self, audio: np.ndarray, language: str | None, initial_prompt: str | None
    ) -> ASRResult:
        import mlx_whisper

        self._ensure_mlx()

        def run(lang: str | None) -> dict:
            return mlx_whisper.transcribe(
                audio.astype(np.float32),
                path_or_hf_repo=local_model_path(self.model_id),
                language=lang,
                # Explicit: without it an English context prompt makes Whisper
                # *translate* Arabic speech instead of transcribing it, which
                # silently destroys the code-switching the project is measuring.
                task="transcribe",
                initial_prompt=initial_prompt,
                condition_on_previous_text=False,  # avoids loop-on-silence drift
                # Word timings are what the streaming commit rule aligns on.
                word_timestamps=True,
                temperature=0.0,
                verbose=None,
            )

        out = run(language)
        # mlx-whisper exposes no language probabilities, so a detection outside
        # the allowed set is corrected from the script it produced.
        if language is None and not _allowed(out.get("language")):
            retry = _allowed_from_script(out.get("text") or "")
            if retry:
                out = run(retry)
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

    def _transcribe_faster_whisper(
        self, audio: np.ndarray, language: str | None, initial_prompt: str | None
    ) -> ASRResult:
        if self._model is None:
            self._load_faster_whisper()

        def run(lang: str | None):  # noqa: ANN202
            return self._model.transcribe(
                audio.astype(np.float32),
                language=lang,
                task="transcribe",  # see the note on the mlx path
                initial_prompt=initial_prompt,
                condition_on_previous_text=False,
                word_timestamps=True,
                temperature=0.0,
                beam_size=max(1, settings.asr_beam_size),
                # The streaming layer gates silence itself; a second VAD here
                # would shift word timings against the buffer.
                vad_filter=False,
            )

        segments, info = run(language)
        # Segments decode lazily, so a detection outside the allowed set is
        # redone before any decoding is spent on the wrong language.
        if language is None and not _allowed(info.language):
            probs = dict(getattr(info, "all_language_probs", None) or [])
            retry = max(settings.asr_allowed_languages, key=lambda k: probs.get(k, 0.0))
            segments, info = run(retry)

        segs = [{
            "start": s.start, "end": s.end, "text": (s.text or "").strip(),
            "avg_logprob": s.avg_logprob, "no_speech_prob": s.no_speech_prob,
            "words": [{"word": w.word, "start": w.start, "end": w.end,
                       "probability": w.probability} for w in (s.words or [])] or None,
        } for s in segments]
        text = " ".join(s["text"] for s in segs if s["text"]).strip()
        logprobs = [s["avg_logprob"] for s in segs if s["avg_logprob"] is not None]
        return ASRResult(
            text=text,
            language=info.language or detect_language(text),
            segments=segs,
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
            "num_beams": max(1, settings.asr_beam_size),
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

    def _transcribe_cohere(self, audio: np.ndarray, language: str | None) -> ASRResult:
        import torch

        if self._model is None:
            self._load_cohere()
        # Arabic unless pinned to English: the Arabic prompt is what the Mixat
        # fine-tune learned, English spans included.
        prompt_language = "en" if language == "en" else "ar"
        inputs = self._processor(audio.astype(np.float32), sampling_rate=settings.sample_rate,
                                 return_tensors="pt", language=prompt_language)
        inputs.to(self._device, dtype=self._dtype)
        with torch.no_grad():
            ids = self._model.generate(**inputs, max_new_tokens=448,
                                       num_beams=max(1, settings.asr_beam_size), do_sample=False)
        text = self._processor.decode(ids, skip_special_tokens=True)
        text = (text[0] if isinstance(text, list) else text).strip()
        return ASRResult(
            text=text,
            language=detect_language(text),
            # No word timings or silence score (the key is left out, not None,
            # so the hallucination filter's default applies): streaming uses
            # utterance mode and keeps its phrase and repetition checks.
            segments=[{"start": 0.0, "end": len(audio) / settings.sample_rate,
                       "text": text, "avg_logprob": None, "words": None}],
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


def _allowed(language: str | None) -> bool:
    allowed = settings.asr_allowed_languages
    return not allowed or language in allowed


def _allowed_from_script(text: str) -> str | None:
    """The allowed language a decode's script points to, for backends that
    report a detected language but no probabilities."""
    allowed = settings.asr_allowed_languages
    if not allowed:
        return None
    if detect_language(text) in ("ar", "mixed") and "ar" in allowed:
        return "ar"
    return "en" if "en" in allowed else allowed[0]


def _is_local(model_id: str) -> bool:
    return Path(model_id).exists()


def _is_cohere(path: Path) -> bool:
    """Whether a local checkpoint is a Cohere Transcribe model, not Whisper."""
    try:
        return json.loads((path / "config.json").read_text(encoding="utf-8")).get("model_type") == "cohere_asr"
    except (OSError, ValueError):
        return False


def _adapted_path() -> Path:
    if not settings.asr_model_adapted:
        raise ValueError(
            "asr_condition='adapted' but FULL_SIGHT_ASR_MODEL_ADAPTED is unset. "
            "Train one with: python -m full_sight.finetune.train_whisper"
        )
    path = Path(settings.asr_model_adapted)
    if not path.exists():
        raise FileNotFoundError(f"adapted checkpoint not found: {path}")
    return path


def resolve_model_id(condition: str, backend: str) -> str:
    """Map (experimental arm, runtime) to concrete weights."""
    if condition == "adapted":
        path = _adapted_path()
        return str(path / CT2_SUBDIR) if backend == "faster_whisper" else str(path)
    return {
        "mlx": settings.asr_model_baseline,
        "faster_whisper": settings.asr_model_baseline_ct2,
        "cohere": settings.asr_model_baseline_cohere,
    }.get(backend, settings.asr_model_baseline_hf)


def resolve_backend(condition: str, backend: str) -> str:
    """The runtime an arm can actually use on this machine."""
    backend = resolve_asr_backend(backend)
    if condition != "adapted":
        return backend
    if _is_cohere(_adapted_path()):
        return "cohere"
    # A local fine-tune has no MLX conversion, so on the Mac it runs on
    # transformers. faster-whisper needs the CTranslate2 copy; without it, fall
    # back rather than fail, and say how to get the fast path.
    if backend == "mlx":
        return "transformers"
    if backend == "faster_whisper" and not (_adapted_path() / CT2_SUBDIR / "model.bin").exists():
        log.warning("adapted checkpoint has no %s/ conversion; using transformers. "
                    "Run scripts/convert_ct2.py for faster decoding with word timings.", CT2_SUBDIR)
        return "transformers"
    return backend


def load_asr(condition: str | None = None, backend: str | None = None) -> WhisperASR:
    """Get the ASR for an experimental arm, cached per (model, backend)."""
    condition = condition or settings.asr_condition
    backend = resolve_backend(condition, backend or settings.asr_backend)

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
