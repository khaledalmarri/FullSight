# Running and training on a Windows PC with an NVIDIA GPU

The same code runs on the Mac (MLX / Metal) and on an NVIDIA PC (CUDA).
`FULL_SIGHT_ASR_BACKEND=auto` (the default) picks the runtime per machine, and a
checkpoint trained on one loads on the other unchanged.

Reference machine: RTX 4070 SUPER (12 GB), Ryzen 5 7600X, 32 GB RAM.

## 1. Install

PowerShell, from the project folder. Python 3.12 or 3.13.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
# CUDA build of torch first, otherwise pip installs the CPU-only one
.\.venv\Scripts\python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -r requirements.txt -r requirements-nvidia.txt
.\.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

Optional:

```powershell
.\.venv\Scripts\python -m pip install -r requirements-optional.txt   # diarization
.\.venv\Scripts\python -m pip install -r requirements-voice.txt      # local voice / voice cloning
winget install Gyan.FFmpeg                                           # MP3 export of audio summaries
winget install UB-Mannheim.TesseractOCR                              # OCR for scanned PDFs
```

Copy `.env.example` to `.env`. Then `python scripts/download_models.py` and
`.\scripts\dev.ps1` (the Windows counterpart of `scripts/dev.sh`).

What `auto` resolves to here: ASR `faster_whisper` (CTranslate2, float16 on the
GPU, with word timings, so live captions use the agreement mode); LLM
`transformers` on CUDA in bfloat16; TTS `chatterbox`. `/api/health` reports
the resolved backends and the device.

## 2. Prepare training data

The manifests in `data/` record absolute Mac paths, so prepare the audio again:

```powershell
python scripts/prepare_mixat.py            # Mixat train/test, ~15 h, CC BY-NC-SA 4.0
python scripts/prepare_english_eval.py     # English regression sets (test only)
python scripts/prepare_english_train.py --hours 3   # English meeting speech for training
```

## 3. Train (Arabic + English)

Large-v3 Turbo with a trained decoder was the best Mixat result so far
(27.4% WER / 8.5% CER on the full test set). On the PC it trains in bf16:

```powershell
python -m full_sight.finetune.train_whisper `
    --manifest data/mixat/manifest.jsonl --no-validation `
    --base-model openai/whisper-large-v3-turbo --freeze-encoder `
    --join-seconds 28 --min-words-per-second 1 `
    --extra-manifest data/english-train/manifest.jsonl `
    --output models/whisper-large-v3-turbo-emirati --convert-ct2
```

* `--extra-manifest` adds English meeting speech to training only, so one
  model handles Arabic, English and code-switched meetings without losing
  English. Check it with `scripts/run_english_regression.py`.
* Out of memory: lower `--batch-size` and raise `--grad-accum` by the same
  factor (the effective batch stays the same).
* Full fine-tune (encoder too): add `--optim adamw_bnb_8bit`, use
  `--batch-size 2 --grad-accum 8`, and drop `--freeze-encoder`.
* `--convert-ct2` writes `models/.../ct2` for the fast GPU backend. To convert
  later: `python scripts/convert_ct2.py models/whisper-large-v3-turbo-emirati`.

Then score it exactly as before, e.g.
`python scripts/benchmark_asr_full.py --model models/whisper-large-v3-turbo-emirati --dtype float16`.

## 4. Use it — on the PC or the Mac

```
FULL_SIGHT_ASR_CONDITION=adapted
FULL_SIGHT_ASR_MODEL_ADAPTED=models/whisper-large-v3-turbo-emirati
```

On the PC it runs through faster-whisper (from `ct2/`). To use it on the Mac,
copy the folder across (the `ct2/` subfolder can be left behind); there it runs
through transformers on Metal. The checkpoint is saved in float32; float16
inference gave identical WER in the full-test benchmark.

## Meeting language

By default each utterance's language is detected, restricted to Arabic and
English (`FULL_SIGHT_ASR_ALLOWED_LANGUAGES`), on every backend. That serves
Arabic meetings, English meetings and code-switched speech. For a meeting known
to be in one language, `FULL_SIGHT_ASR_LANGUAGE=ar` or `en` pins it and avoids
misdetected short turns. `FULL_SIGHT_ASR_BEAM_SIZE=5` trades latency for accuracy.

## Speaking summaries in your own voice

With `requirements-voice.txt` installed, record 10-30 s of clean speech (quiet
room, no music) and set `FULL_SIGHT_TTS_VOICE_REFERENCE` to the WAV. An Arabic
recording in `FULL_SIGHT_TTS_VOICE_REFERENCE_AR` gives better Arabic summaries.
`data/voice/` is git-ignored for this purpose. Clone only your own voice or one
whose owner has consented; Chatterbox watermarks its output as synthetic.
