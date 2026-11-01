# Configuration

Everything lives in `full_sight/config.py`. Override with `FULL_SIGHT_*`
environment variables or a `.env` file in the project root:

```bash
FULL_SIGHT_ASR_CONDITION=adapted
FULL_SIGHT_ASR_MODEL_ADAPTED=models/whisper-small-emirati
FULL_SIGHT_HF_TOKEN=hf_...
FULL_SIGHT_TTS_BACKEND=say
```

An experiment is described by a config dump plus a commit, which is why the eval
runner writes the relevant settings into `results.json`.

## Speech recognition

| Setting | Default | Notes |
|---|---|---|
| `asr_backend` | `mlx` | `mlx` for Metal inference; `transformers` to run a fine-tune |
| `asr_condition` | `baseline` | which arm is live; logged on every segment |
| `asr_model_baseline` | `mlx-community/whisper-small-mlx` | the unmodified arm |
| `asr_model_baseline_hf` | `openai/whisper-small` | same model, transformers runtime |
| `asr_model_adapted` | *unset* | path to the Emirati fine-tune |
| `asr_language` | `None` | **leave unset**: forcing a language breaks code-switching |

## Streaming

| Setting | Default | Notes |
|---|---|---|
| `window_seconds` | `8.0` | hard cap on the decode buffer; bounds cost per tick |
| `commit_seconds` | `4.0` | safety net only: force-commit when decodes keep disagreeing |
| `chunk_seconds` | `1.0` | audio pulled per tick — the agreement interval |
| `asr_context_seconds` | `2.0` | committed audio kept so word onsets are not clipped |
| `asr_context_prompt` | `true` | feed settled text back as decoding context |
| `asr_term_prompt` | `false` | experiment: prompt Whisper with glossary + agenda + document names/acronyms (`asr/terms.py`). Also enables prompting in utterance mode |
| `asr_glossary_path` | `data/glossary.txt` | organisation terms, one per line, `#` comments; skipped if absent |
| `max_segment_seconds` | `12.0` | force a caption break when a speaker runs on |
| `vad_energy_threshold` | `0.0025` | RMS below this is silence, not decoded |

Captions settle by **local agreement between consecutive decodes**, not by a time
boundary (see ARCHITECTURE.md). So `chunk_seconds` is the real latency dial — it
is how long agreement takes to arrive — and `commit_seconds` only fires when
agreement fails.

`asr_context_prompt` is the consequential one. Off, Arabic tends to come back
romanised and decoder loops appear; on, an English prompt can bias a following
Arabic turn toward English. It is a genuine ablation for the report, not a detail.

## LLM

| Setting | Default | Notes |
|---|---|---|
| `llm_backend` | `mlx` | `transformers` to run unquantised |
| `llm_model` | `mlx-community/Qwen3-4B-Instruct-2507-4bit` | 4-bit, fits beside Whisper |
| `llm_temperature` | `0.2` | low: these tasks must track their sources |
| `sequential_models` | `true` | load the LLM only after evicting ASR weights |

## Retrieval

| Setting | Default | Notes |
|---|---|---|
| `embedding_model` | `intfloat/multilingual-e5-small` | cross-lingual by construction |
| `chunk_tokens` | `220` | |
| `chunk_overlap_tokens` | `40` | keeps a boundary-spanning fact retrievable |
| `retrieval_top_k` | `6` | |
| `retrieval_min_score` | `0.30` | **below this, QA must answer "unavailable"**. multilingual-e5 scores unrelated text ≈ 0.70, so at 0.30 this never fires; calibrate with `scripts/eval_retrieval.py` |
| `retrieval_hybrid` | `false` | fuse BM25 keyword ranking with dense ranking (RRF); turn on if `eval_retrieval.py` shows a gain |
| `retrieval_keyword_coverage` | `0.6` | share of the query's IDF weight a passage needs to enter on keywords alone |

`retrieval_min_score` is the honesty dial. Too low and the model gets weak evidence
it will try to use; too high and answerable questions get declined. Tune it on the
eval set's unanswerable questions, not by feel.

## OCR

| Setting | Default | Notes |
|---|---|---|
| `ocr_enabled` | `true` | needs `brew install tesseract tesseract-lang` |
| `ocr_languages` | `ara+eng` | |
| `ocr_min_chars_per_page` | `60` | a PDF page below this is treated as scanned |
| `ocr_dpi` | `200` | |

## Diarization

| Setting | Default | Notes |
|---|---|---|
| `diarize_model` | `pyannote/speaker-diarization-community-1` | gated: accept terms on HF |
| `hf_token` | *unset* | required for the gated model |

## TTS

| Setting | Default | Notes |
|---|---|---|
| `tts_backend` | `say` | local macOS voices; MP3 conversion requires ffmpeg |
| `external_tts_allowed` | `false` | explicit deployment opt-in before the existing experimental Edge backend can send approved text |
| `tts_voice_ar` | `ar-AE-HamdanNeural` | Emirati Arabic |
| `tts_voice_en` | `en-US-AndrewNeural` | |

Only approved summary text is ever sent. `say` removes network egress entirely.

## Server

`host` `127.0.0.1`, `port` `8000`. Loopback only — bearer authentication and invitation checks are enforced, but
the participant model is cooperative, not enforced.
