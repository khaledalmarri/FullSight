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
.\.venv\Scripts\python -m pip install --no-deps -r requirements-voice.txt   # local voice / voice cloning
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

### The most accurate model: Cohere Transcribe Arabic, fine-tuned

```powershell
.\.venv\Scripts\python scripts\localize_mixat.py --splits test,train
.\.venv\Scripts\python -m full_sight.finetune.train_cohere --manifest data\mixat\audio\manifest.jsonl
```

Training takes about 3 minutes and 9.4 GB on an RTX 4070 SUPER. On the full
Mixat test it scores 15.27% WER / 5.49% CER, against 20.15% / 6.55% for the
adapted Whisper Turbo (`data/experiments/full-test-pc/RESULTS.md`). Use it with:

```
FULL_SIGHT_ASR_CONDITION=adapted
FULL_SIGHT_ASR_MODEL_ADAPTED=models/cohere-transcribe-arabic-mixat-decoder
```

FullSight sees that the checkpoint is a Cohere model and switches to the
`cohere` backend by itself; `/api/health` reports `"asr_backend": "cohere"`.
It needs about 4.2 GB of GPU memory. It has no word timings, so live captions
use utterance mode (a caption per pause rather than word-by-word), and no
language detection: it decodes with the Arabic prompt, which also writes English
spans in English. Set `FULL_SIGHT_ASR_LANGUAGE=en` for an English-only meeting.

## Meeting language

By default each utterance's language is detected, restricted to Arabic and
English (`FULL_SIGHT_ASR_ALLOWED_LANGUAGES`), on every backend. That serves
Arabic meetings, English meetings and code-switched speech. For a meeting known
to be in one language, `FULL_SIGHT_ASR_LANGUAGE=ar` or `en` pins it and avoids
misdetected short turns. `FULL_SIGHT_ASR_BEAM_SIZE=5` trades latency for accuracy.

## Speaking summaries in your own voice

Recordings of your voice are personal biometric data: `data/voice/` is
git-ignored, so they stay on this PC. Clone only your own voice or one whose
owner has consented; Chatterbox watermarks its output as synthetic.

### 1. Record

Use the Windows **Sound Recorder** app. In its settings, set the format to
**WAV** and pick your best microphone. Record in a quiet room with no music or
fan noise, about 20 cm from the mic, at your normal speaking pace.

```powershell
mkdir data\voice\en, data\voice\ar
copy docs\voice-scripts\en.txt data\voice\en\script.txt
copy docs\voice-scripts\ar.txt data\voice\ar\script.txt
```

- Read each line of `script.txt` as its own recording and save it with its
  line number: `01.wav`, `02.wav`, ... `20.wav`. Say exactly what the line says;
  if you change a word, change it in `script.txt` too.
- Then record one continuous 15-25 s clip per language, reading a few lines
  calmly, and save it as `data\voice\me-en.wav` and `data\voice\me-ar.wav`.
  These are the voice-cloning references, so keep them outside the numbered
  folders.

### 2. Clone your voice for summaries

```powershell
.\.venv\Scripts\python -m pip install --no-deps -r requirements-voice.txt
```

`--no-deps` matters: without it pip downgrades torch to a CPU-only build and
breaks the Cohere ASR. The first synthesis downloads the Chatterbox weights;
after that a short summary takes about 15 s.

The references are 15-25 s cuts from a longer reading, made at a pause. Any
clean single-speaker recording works; an Emirati-dialect reference gives the
Arabic summaries a more Emirati delivery.

Then add to `.env`:

```
FULL_SIGHT_TTS_BACKEND=chatterbox
FULL_SIGHT_TTS_VOICE_REFERENCE=data/voice/me-en.wav
FULL_SIGHT_TTS_VOICE_REFERENCE_AR=data/voice/me-ar.wav
```

### OmniVoice (the default here since 2026-11-15)

A zero-shot bake-off on your own recordings beat the fine-tuned Chatterbox
adapter in both languages (`data/voice/bakeoff/`). OmniVoice (k2-fsa, Apache
2.0) needs only additions to the main environment, no `--no-deps`:

```powershell
.\.venv\Scripts\python -m pip install omnivoice
```

It clones from a 3-10 s clip and must be given the clip's exact words, in a
`.txt` with the same name beside it:

```
FULL_SIGHT_TTS_BACKEND=omnivoice
FULL_SIGHT_TTS_VOICE_REFERENCE=data/voice/me-en-omni.wav      # + me-en-omni.txt
FULL_SIGHT_TTS_VOICE_REFERENCE_AR=data/voice/me-ar-omni.wav   # + me-ar-omni.txt
```

Undiacritised Arabic is ambiguous, and OmniVoice sometimes guesses the wrong
vowels (اتفق, المحدثة). Words listed in `full_sight/tts/tashkeel.txt` get their
tashkeel before synthesis; add a line there when you hear a misread word.
Diacritising only the ambiguous word sounded better than diacritising whole
sentences. `FULL_SIGHT_TTS_SEED` (default 1) keeps the delivery reproducible.

### 3. Check how well each ASR model hears you

The numbered recordings double as a personal ASR test:

```powershell
.\.venv\Scripts\python scripts\voice_test.py data\voice\ar --download
.\.venv\Scripts\python scripts\voice_test.py data\voice\en --download
```

`--download` fetches missing Hugging Face models on the first run. The
Mixat-adapted models from the Mac live under `models/` and are skipped until you
copy them over.

### 4. If cloning is not good enough

Zero-shot cloning copies the tone of your voice but not its accent or
delivery: those come from the base model, and only the first 6 s of the
reference shapes the style. Fine-tuning on your recordings moves them.

Read the modules of the master voiceover script, one recording per version:

```powershell
.\.venv\Scripts\python scripts\split_voiceover_script.py "my voice\script\complete_voiceover_scripts_modules_1_15.md"
```

This writes `my voice\script\N.txt`, where module m, version v (1 Emirati,
2 MSA, 3 English) is N = 3(m-1)+v. Save each reading as
`my voice\recording\N.wav`. All 15 modules give about 18 minutes per version.
Then train (about 2 minutes for one module; a few GB of GPU memory):

```powershell
.\.venv\Scripts\python -m full_sight.finetune.train_chatterbox --recordings "my voice" `
    --reference ar data\voice\me-ar-mid.wav --reference en data\voice\me-en-mid.wav `
    --output models\chatterbox-me
```

It trains on the MSA and English readings (`--varieties` to change that), holds
10% out and saves an adapter at several steps, each with `test-ar.wav` and
`test-en.wav` rendered beside it. Pick the step that sounds most like you,
ideally where the logged validation loss is lowest, since later steps memorise
the recordings. With more audio, raise `--steps` and `--save-at`. Then:

```
FULL_SIGHT_TTS_VOICE_ADAPTER=models/chatterbox-me/step-50
FULL_SIGHT_TTS_VOICE_REFERENCE=data/voice/me-en-mid.wav
FULL_SIGHT_TTS_VOICE_REFERENCE_AR=data/voice/me-ar-mid.wav
```

Keep the references the adapter was trained with. For a more Emirati accent,
Habibi-TTS has a UAE checkpoint, but its license (CC-BY-NC-SA) rules out
commercial use.
