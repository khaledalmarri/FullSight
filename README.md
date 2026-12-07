# Full Sight

A multilingual meeting assistant for Emirati Arabic and English. Local prototype
implementing the proposal in `../Full_Sight.pdf`.

The research question: **does adapting speech recognition to Emirati speech
improve the factual reliability of the meeting outputs that depend on it?** The
system is built so that question can be answered — the speech model is a swappable
condition, and every downstream output carries the provenance needed to score it.

## What it does

| Stage | Module | Output |
|---|---|---|
| Ingest `.docx` / `.pdf` / `.pptx`, OCR scanned pages | `full_sight/ingest` | passages with locators (`p. 4`, `slide 7`) |
| Retrieve across Arabic and English | `full_sight/retrieval` | one index over documents **and** live transcript |
| Draft a bilingual agenda | `full_sight/llm/tasks.py` | editable items, each citing its source |
| Capture host mic + meeting audio | `full_sight/audio` | one mono stream |
| Transcribe with stable captions | `full_sight/asr` | committed segments + measured latency |
| Translate per participant | `full_sight/llm/tasks.py` | cached per segment, computed on demand |
| Answer questions in-meeting | `full_sight/llm/tasks.py` | cited answer, **or** an explicit "unavailable" |
| Diarize and map speakers | `full_sight/diarize` | provisional labels, account mappings marked as assertions |
| Summarise and synthesise | `full_sight/llm`, `full_sight/tts` | MSA + English text, audio only after approval |
| Score both ASR arms | `full_sight/eval` | WER by variety, citation support, latency, RTF |

## Models

| Job | Default | Alternative | Evidence |
|---|---|---|---|
| Speech recognition | Cohere Transcribe Arabic, decoder fine-tuned on Mixat ([KhaledAlMarri/cohere-transcribe-arabic-mixat-emirati](https://huggingface.co/KhaledAlMarri/cohere-transcribe-arabic-mixat-emirati)): 15.3% WER on the full Mixat test | Whisper Large-v3 Turbo, decoder fine-tuned on Mixat ([KhaledAlMarri/whisper-large-v3-turbo-mixat-emirati](https://huggingface.co/KhaledAlMarri/whisper-large-v3-turbo-mixat-emirati)): 20.2% WER, word-by-word captions | `data/experiments/full-test/RESULTS.md` |
| Language model (agenda, translation, answers, summaries) | Gemma 4 26B-A4B, 4-bit MLX, on a Mac (15.5 GB) | Qwen3-4B-Instruct-2507 on a 12 GB GPU or a smaller Mac | `data/experiments/llm-compare-2026-12-07/REPORT.md` |
| Cross-lingual retrieval | multilingual-E5-small | | `data/experiments/` |
| Speech output | OmniVoice, local Arabic + English voice cloning | macOS `say`, Chatterbox | `data/experiments/tts-roundtrip/RESULTS.md` |
| OCR | Tesseract `ara+eng` | | `data/experiments/ocr/` |
| Speaker labels | pyannote Community-1 (not evaluated) | | |

Copy `.env.example` to `.env`: it selects these defaults. Put the fine-tuned speech
checkpoints in `models/` (download from the links above, or rebuild them with
`full_sight.finetune`).

## Install

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-apple.txt
pip install -r requirements-optional.txt        # diarization (gated model)
brew install tesseract tesseract-lang           # OCR for scanned PDFs
```

`requirements-apple.txt` is the MLX stack — Metal-accelerated Whisper and the
language models on Apple silicon. On a Windows/Linux PC with an NVIDIA GPU, install the CUDA build
of torch and `requirements-nvidia.txt` instead; see
[`docs/WINDOWS_NVIDIA.md`](docs/WINDOWS_NVIDIA.md) for setup and GPU training.
The default `auto` backends pick the right runtime on either machine, and a
model trained on one runs on the other.

## Run it

Full Sight is two services: a **Python backend** (speech recognition, the
language model, retrieval, and the database) and a **Next.js frontend** (the
interface). Start both:

```bash
pip install -r requirements.txt -r requirements-apple.txt
cd frontend && npm install && cd ..

python scripts/download_models.py      # one-time preparation before meetings
./scripts/dev.sh                       # backend :8000, frontend :3000
BACKEND_PORT=8010 ./scripts/dev.sh     # if :8000 is taken
```

Then open **http://localhost:3000** and sign in. A fresh database seeds one
administrator — **`admin@fullsight.local`** / **`fullsight-admin`** — which the
sign-in page tells you. Change it from Admin immediately; the default is
published here, so it is only safe once replaced.

The backend port serves the API only; the old built-in interface has been removed.
Use the frontend on port 3000 for all app pages.

**Administrators** land on `/admin`, where they create the accounts people sign
in with and the **teams** that make a meeting for a whole group one choice
instead of eight checkboxes. **Everyone else** lands on `/dashboard` with their
scheduled, previous and declined meetings.

Headless, without the frontend:

```bash
python scripts/make_demo_meeting.py    # synthesise a bilingual meeting to work on
python scripts/demo.py                 # whole pipeline, stage by stage
```

The demo meeting is a TTS stand-in so the plumbing is runnable before consented
recordings exist. It says nothing about Emirati speech — reported numbers come
from the annotated corpus.

## Architecture

```
frontend/              Next.js 16 (App Router, TypeScript, Tailwind v4)
  src/app/login        username + password; routes admins to /admin, others to /dashboard
  src/app/dashboard    scheduled / previous / declined meetings
  src/app/calendar     month grid
  src/app/admin        accounts and teams (admin only, its own route)
  src/app/meetings/[id]  one meeting: agenda, summary, and the live room
  src/app/guide        in-app user guide

full_sight/            Python backend
  db/                  SQLAlchemy models + SQLite engine
  directory/           accounts, scrypt password hashing, bearer tokens, teams
  session/             meeting runtime + persistence
  asr/ llm/ retrieval/ ingest/ diarize/ tts/   the pipeline
  web/app.py           FastAPI: REST + the captions WebSocket
  eval/ finetune/      the experiment
```

The database holds what a user browses between meetings — the meeting
catalogue, accounts, teams. It deliberately does **not** hold live runtime
state: websocket listeners, capture threads and the rolling ASR buffer die with
their process, and a row claiming a meeting is `live` after a restart would be
a lie. Interrupted capture comes back as `paused`; committed transcript segments,
private chat history, extracted document passages and approvals survive restart.

## Planner implementation

The implementation review and remaining verification work are recorded in
[`planner.md`](planner.md). Meetings now enforce invitation access and organizer
controls, with private persistent Q&A, agenda approval, synchronized document
presentation, pause/resume/end controls, and approved PDF/MP3 exports.

Install LibreOffice for local Word/PowerPoint page previews and ffmpeg for local
MP3 conversion. Speech output uses OmniVoice when `.env` selects it (as `.env.example`
does; install `requirements-voice.txt`), otherwise macOS `say`. External TTS requires
an explicit deployment opt-in; external web search remains unconfigured. Raw
capture audio is not retained by the web application. Permanent meeting deletion
is not exposed; cancellation retains records.

English/Arabic controls and RTL layout are available from the sidebar language
selector. Model-quality, Teams audio, speaker attribution and load testing still
require measured trials. See the verification log in the planner before treating
an implementation check as a quality or deployment-readiness result.

## Where it stands

Every stage has been run end to end on this machine against the generated demo
meeting. Reference figures (whisper-small via MLX, 68s demo audio):

| | |
|---|---|
| Overall WER | 0.103 (MSA 0.167 · English 0.068) |
| Caption latency, real-time replay | median 1.47s · p90 3.56s |
| Real-time factor | 0.05 decode, 0.31 full loop |
| Unanswerable questions correctly declined | 2 / 2 |

Those describe the *pipeline*, not Emirati speech — the demo audio is TTS MSA, so
the `emirati` and `code_switched` columns are empty by construction. Real numbers
need the annotated corpus; see [`docs/STATUS.md`](docs/STATUS.md) for what is
verified, what is blocked, and the limits worth stating in the report.

Two one-time steps unlock the remaining stages:

```bash
brew install tesseract tesseract-lang    # OCR for scanned PDFs
# accept the terms at huggingface.co/pyannote/speaker-diarization-community-1
```

## Tests

```bash
pytest -q                           # backend and planner contract tests, no model downloads
ruff check .
cd frontend && npx tsc --noEmit && npx eslint src
```
