"""Central configuration for Full Sight.

Every tunable lives here so that an experiment is fully described by a config
dump plus a git commit. Values can be overridden with FULL_SIGHT_* env vars or a
.env file; see docs/CONFIG.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

CaptionLanguage = Literal["original", "ar", "en"]
"""The three choices behind the single Caption language control (proposal §2)."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FULL_SIGHT_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---------------- paths ----------------
    data_dir: Path = DATA_DIR
    uploads_dir: Path = DATA_DIR / "uploads"
    recordings_dir: Path = DATA_DIR / "recordings"
    index_dir: Path = DATA_DIR / "index"
    outputs_dir: Path = DATA_DIR / "outputs"
    eval_dir: Path = DATA_DIR / "eval"
    database_path: Path = DATA_DIR / "fullsight.db"
    """SQLite file holding the meeting catalogue and user directory. Live
    runtime state is never written here — see full_sight/db/engine.py."""

    # ---------------- ASR ----------------
    asr_backend: Literal["mlx", "transformers"] = "mlx"
    """mlx = fast Metal inference for the *unmodified* baseline.
    transformers = required to run a locally fine-tuned (Emirati-adapted) model."""

    asr_model_baseline: str = "mlx-community/whisper-small-mlx"
    asr_model_baseline_hf: str = "openai/whisper-small"
    asr_model_adapted: Path | None = None
    """Path to the Emirati-adapted checkpoint produced by full_sight.finetune."""

    asr_condition: Literal["baseline", "adapted"] = "baseline"
    """Which arm of the experiment is live. Logged with every transcript."""

    asr_language: str | None = None
    """None lets Whisper detect per window, which is what code-switched
    Emirati/English speech needs. Set 'ar'/'en' only for controlled ablations."""
    asr_allowed_languages: list[str] = ["ar", "en"]
    """When detecting, choose only among these. Whisper labels noise as an
    arbitrary language ("Obrigado.") — this keeps it to ones a meeting uses.
    Empty = unrestricted. transformers backend only."""

    # ---------------- streaming ----------------
    sample_rate: int = 16_000
    chunk_seconds: float = 1.0
    """Audio pulled from the source per tick."""
    window_seconds: float = 8.0
    """Rolling context Whisper decodes. Longer = better, slower."""
    commit_seconds: float = 4.0
    """Audio older than this is 'stable' and committed to the transcript."""
    vad_energy_threshold: float = 0.0025
    """RMS below this is treated as silence and not decoded (saves latency)."""
    vad_noise_multiplier: float = 3.0
    """Utterance mode: speech must be this many times the room's noise floor."""
    vad_max_threshold: float = 0.01
    """Ceiling on the noise-adapted threshold; laptop-mic speech sits well above it."""
    min_speech_seconds: float = 0.4
    max_segment_seconds: float = 12.0
    """Force a caption break when a speaker runs on without punctuation."""
    asr_context_seconds: float = 2.0
    """Committed audio kept in the decode buffer so word onsets are not clipped."""
    asr_context_prompt: bool = True
    """Feed settled text back as decoding context. Helps terminology; can bias
    the decoder toward the prompt's language, so it is an ablation knob."""
    asr_term_prompt: bool = False
    """Prompt Whisper with the meeting's vocabulary: glossary, agenda titles and
    names/acronyms mined from the documents (asr/terms.py). Off by default so
    the measured baseline is unchanged; it is an experiment until scored on
    meetings that come with documents."""
    asr_glossary_path: Path | None = DATA_DIR / "glossary.txt"
    """Organisation terms, one per line, always placed first in the term prompt.
    A missing file is simply skipped."""
    streaming_mode: Literal["auto", "agreement", "utterance"] = "auto"
    """'agreement' commits words two decodes agree on (needs word timings);
    'utterance' decodes each complete utterance once at a pause. 'auto' uses
    utterance mode on backends without word timings (transformers)."""
    utterance_pause_seconds: float = 0.6
    """Silence that ends an utterance in utterance mode."""
    utterance_max_seconds: float = 20.0
    """A longer run without a pause is cut at its quietest point."""

    # ---------------- diarization ----------------
    diarize_enabled: bool = True
    diarize_model: str = "pyannote/speaker-diarization-community-1"
    hf_token: str | None = None

    # ---------------- LLM ----------------
    llm_backend: Literal["mlx", "transformers", "vllm"] = "mlx"
    llm_vllm_url: str = "http://127.0.0.1:8020/v1"
    llm_vllm_model: str = "fullsight-qwen"
    llm_vllm_timeout: float = 120.0
    llm_model: str = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    llm_model_hf: str = "Qwen/Qwen3-4B-Instruct-2507"
    llm_max_tokens: int = 1024
    llm_temperature: float = 0.2
    """Low: agenda/answers/summaries must track the sources, not invent."""

    # ---------------- retrieval ----------------
    embedding_model: str = "intfloat/multilingual-e5-small"
    chunk_tokens: int = 220
    chunk_overlap_tokens: int = 40
    retrieval_top_k: int = 6
    retrieval_min_score: float = 0.30
    """Below this the QA layer must answer "unavailable" rather than guess."""
    retrieval_hybrid: bool = False
    """Fuse BM25 keyword ranking with the dense ranking (retrieval/keyword.py).
    Off until scripts/eval_retrieval.py shows it helps on real questions."""
    retrieval_keyword_coverage: float = 0.6
    """Share of the query's IDF weight a passage must match to be admitted on
    keywords alone. Guards the "not in the sources" decline."""

    # ---------------- OCR ----------------
    ocr_enabled: bool = True
    ocr_languages: str = "ara+eng"
    ocr_min_chars_per_page: int = 60
    """A PDF page with less extracted text than this is treated as scanned."""
    ocr_dpi: int = 200

    # ---------------- TTS ----------------
    tts_backend: Literal["edge", "say"] = "say"
    external_tts_allowed: bool = False
    """Deployment opt-in for sending approved text to an external TTS provider."""
    tts_voice_ar: str = "ar-AE-HamdanNeural"
    tts_voice_en: str = "en-US-AndrewNeural"

    # ---------------- resources ----------------
    sequential_models: bool = True
    """36 GB unified memory: hold one large model at a time (proposal §2)."""

    # ---------------- server ----------------
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: list[str] = [
        "http://localhost:3000", "http://127.0.0.1:3000",
        "http://localhost:3001", "http://127.0.0.1:3001",
    ]
    """Origins the Next.js frontend is served from. Loopback only — this API
    is intended for local prototype use; production hosting is not configured."""

    def ensure_dirs(self) -> None:
        for d in (
            self.data_dir, self.uploads_dir, self.recordings_dir,
            self.index_dir, self.outputs_dir, self.eval_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
