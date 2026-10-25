# Full Sight — Platform Requirements and Verification Planner

Author: Khaled AlMarri  
Date: 1 October 2026  
Status: Updated on 2 October 2026. Training, model activation, interface refresh, scoped browser checks, baseline freeze and the full Mixat test-set ASR benchmark are complete. Error analysis of names/terms/dates, real meeting trials and human quality scoring remain open. **Resume with section 15, step 2 (last item) and step 3.**

## Purpose and scope

Use this planner to check the already-created Full Sight platform against the agreed plan and record gaps. It is a working government-sector meeting-assistant prototype, with a future path to government deployment. Government readiness and error-free operation are not established by this document.

Teams provides the call. Full Sight provides document preparation, an approved agenda, synchronized presentation viewing, multilingual captions, private agent questions, and approved bilingual text and audio summaries.

Checked items have implementation evidence from the tests and local checks in sections 12–14. Unchecked items may be implemented but remain partially verified, require measured human/audio trials, or depend on an unresolved decision. Model-stub tests establish software contracts, not linguistic accuracy. Section 12 preserves the initial audit; subsequent evidence in sections 13–14 supersedes its earlier pending statuses within the stated scope.

## Roles and permissions

| Capability | Administrator | Organizer | Invited participant |
|---|---|---|---|
| Create accounts | Yes | No | No |
| Create a team | Yes as a user | Yes | Yes |
| Change team name or membership; delete team | Yes | No | No |
| Create a meeting | Yes as a user | Yes | Yes; becomes its organizer |
| Edit meeting setup before start; cancel own meeting | According to organizer role | Yes | No |
| Upload, add, replace, remove meeting documents before start | According to organizer role | Yes | No |
| Approve agenda; control presentation and capture | According to organizer role | Yes | No |
| Correct transcript; rename speaker labels | According to organizer role | Yes | No |
| View meeting documents and captions | When invited | Yes | Yes |
| Ask private questions and access own history | When invited | Yes | Yes |
| Edit and approve summaries | According to organizer role | Yes | No |

Administrator access to other users' private chats, permanent meeting deletion, and record retention are undecided. Do not infer these permissions from the administrator role.

## 1. Accounts, teams and meeting setup

- [x] Only administrators can create accounts; no public self-registration.
- [x] Every participant uses their own account.
- [x] Users can create reusable teams and set initial membership.
- [x] Only administrators can subsequently modify or delete teams.
- [x] Meeting creation includes title, date/time, individual participants or a team, and documents.
- [x] Organizer can edit date/time, participants and documents before the meeting starts.
- [x] Organizer can cancel a meeting; cancellation is distinct from permanent deletion.
- [x] Only invited accounts can access a meeting and its records.

SSO is a future enhancement. A proposed home screen with upcoming meetings, past meetings, teams and a Create meeting button was not explicitly confirmed.

## 2. Documents and agenda

- [x] Organizer uploads the main document and supporting documents; participants cannot upload.
- [x] Read Arabic and English Word, PDF and PowerPoint content.
- [x] Display Word/PDF as pages and PowerPoint as slides, preserving source layout as closely as supported.
- [x] All invited participants can view all meeting documents.
- [x] Generate an editable Arabic/English agenda and discussion topics from document contents, with source references.
- [x] Organizer reviews and approves the agenda before participants see it.
- [x] Adding, removing or replacing documents after approval changes agenda status to **Needs review** and requires reapproval.
- [x] Organizer can reuse a previous agenda and select previous action items for the next proposed agenda.

Full Sight extracts actions but does not track completion. It cannot automatically determine which previous actions are unfinished. Scanned-document OCR and its supported limits must be verified separately.

## 3. Live meeting and presentation

- [x] Teams remains the calling platform; Full Sight does not provide its own call.
- [x] Organizer controls the shared presentation and current page/slide.
- [ ] Participants follow the organizer by default, can browse independently, and can use **Return to presenter**.
- [ ] Presentation is central, captions below, private agent chat in a side panel.
- [x] Multiple invited accounts see synchronized presentation updates and shared caption content.
- [x] Interface supports English and Arabic, including right-to-left layout; scoped desktop/mobile browser checks passed. Complete localization and live multi-account review remain open.

## 4. Audio capture, transcription and caption language

- [x] Only organizer can start/stop Full Sight capture.
- [ ] Initially test organizer microphone capture of their voice and Teams voices played through speakers.
- [ ] If capture quality is insufficient, use direct Teams output routing plus organizer microphone input.
- [x] Stop capture pauses transcription; **End meeting** ends the session and triggers draft summaries.
- [ ] Preserve original Emirati Arabic, MSA and English speech in the source transcript, including language switching.
- [x] One caption-language selector per participant: **Original / Arabic (MSA) / English**.
- [ ] Translate into the selected language when needed; participants do not manage separate transcription/translation buttons.
- [x] One participant changing caption language does not change another participant's view.
- [ ] Provisional speaker labels are Speaker 1/2/etc.; organizer may rename them or leave them unchanged.
- [x] Only organizer can correct transcript errors.

A microphone hearing loudspeakers is a candidate prototype route, not a proven reliable integration. Account login alone cannot identify speakers in mixed host audio. Test capture early enough to prevent audio faults from invalidating the caption pipeline.

## 5. Private Ask Full Sight

- [x] Typed questions only; no voice-question interface in this scope.
- [x] Answers use all meeting documents and completed transcript segments available so far.
- [x] During-meeting answers do not claim knowledge of speech not yet transcribed.
- [ ] Cite document passages/pages/slides or transcript timestamps with navigable references.
- [x] State when meeting sources do not support an answer.
- [x] Questions, answers and history are private to the requesting participant, not broadcast.
- [x] Users can access their private history after the meeting and continue asking about final transcript/documents.
- [x] Web-search toggle is off by default; user switches it on/off before each question as needed.
- [ ] When enabled, web search returns cited external information clearly distinguished from meeting evidence.
- [x] When disabled, no web request is made for the question.

External search provider and the handling of confidential content in queries are unresolved deployment decisions. A participant enabling search does not by itself establish organizational permission to send meeting content externally.

## 6. Summaries, actions and exports

- [x] End meeting generates draft text summaries in MSA Arabic and English.
- [ ] Both include key discussion points, decisions, action items, owners and deadlines.
- [ ] Missing owners/deadlines are **Not specified**, rather than invented.
- [x] Users can copy extracted action items; no status tracking or action-management workflow.
- [x] Organizer can edit both text summaries and must approve them before downloads or audio generation.
- [ ] Generate Arabic and English spoken summaries from approved summary text: locally with Chatterbox Multilingual, optionally in the organizer's own consented cloned voice, or through an approved external TTS API.
- [x] Editing summary text after approval requires renewed approval and regeneration of affected audio; outdated MP3s must not appear current.
- [x] Approved outputs download as **PDF and MP3**.

Audio editing means editing summary text and regenerating speech, not trimming or editing recorded audio.

## 7. Agreed model architecture and research evaluation

Planned components: local ASR (Whisper Small baseline, Emirati adaptation experiment), local LLM (Qwen3-4B starting candidate) for agenda, translation, questions and summaries, and TTS (local Chatterbox Multilingual with optional own-voice cloning; an external TTS API only after approval). Development machines: Apple M4 Max with 36 GB unified memory, and a Windows PC with an NVIDIA RTX 4070 SUPER (12 GB, CUDA). Model choices and concurrent performance require validation on that machine.

- [ ] Verify document extraction on Arabic/English Word, PDF and PowerPoint, including tables and slide reading order.
- [ ] Evaluate agenda coverage and source grounding against human references.
- [ ] Compare base and adapted ASR on identical held-out meetings and speakers, with no training/test leakage.
- [ ] Benchmark **Cohere Transcribe Arabic** (2B, Apache 2.0, open weights) on the Mixat test set against the adapted Whisper Large-v3 Turbo (20.15% WER / 6.55% CER after the 25 October scoring correction). Falcon-ASR (TII) is excluded until its weights are published; in October 2026 it was demo-only.
- [ ] Report transcription error separately for Emirati, MSA, English and mixed-language speech.
- [ ] Measure stable original-caption and translated-caption delay from the end of a spoken phrase.
- [ ] Assess translation meaning and bilingual summary factual accuracy/coverage with bilingual human review.
- [ ] Compare final pipeline outputs before and after ASR adaptation, keeping downstream settings fixed.
- [ ] Evaluate decisions and action extraction, including owners/deadlines and invented commitments.
- [ ] Evaluate speaker attribution, evidence-supported Q&A, and refusal to invent unsupported answers.
- [ ] Check Arabic/English TTS intelligibility and faithfulness to approved text.
- [ ] Record the organizer's own voice from the scripted English and Arabic sentences in `docs/voice-scripts/`, and compare cloned-voice summaries with the stock voice for intelligibility, accent and faithfulness.
- [ ] Measure multi-user performance and memory under the intended demo load.

Numeric acceptance targets, participant capacity, meeting length, and maximum file size remain to be set from initial measurements, not assumed.

## 8. Verification scenarios

| ID | Scenario | Expected result | Status |
|---|---|---|---|
| V01 | Non-admin attempts account creation or team modification/deletion | Rejected by backend, not merely hidden in UI | Passed — account/team boundary tests |
| V02 | Uninvited account uses a meeting/file/chat URL directly | Access denied | Passed — anonymous and uninvited admin denied; socket identity checked |
| V03 | Organizer changes documents after agenda approval | Needs review; reapproval required | Passed — replace/remove/main-document changes revoke agenda approval |
| V04 | Two participants select different caption languages | Each receives their selected view | Passed (API) — independent selections; translation quality unverified |
| V05 | Participant browses slides then returns to presenter | Independent browsing works; current shared slide restored | Partial — shared page updates tested; independent browsing UI awaits visual QA |
| V06 | Host and remote Teams speaker speak, including overlap | Capture quality, missing speech and duplicate/echo segments measured | Unverified — real Teams/speaker/overlap recording trial needed |
| V07 | Capture paused, resumed, then meeting ended | No captions during pause; continuity on resume; draft summaries on end | Passed with stub ASR — pause, timestamp continuity, end and draft generation |
| V08 | Participant asks a private question | Other participants cannot read question, response or history | Passed — no broadcast; per-account history persists |
| V09 | Ask unsupported question with web off/on | Grounded limitation with web off; cited external result when enabled | Partial — local limitation tested; web-on reports unconfigured (409) |
| V10 | Action lacks owner or deadline | Not specified; no invented assignment | Partial — missing fields remain null and exports say Not specified; human extraction review pending |
| V11 | Organizer approves then edits summary | Approval invalidated; affected audio regenerated after reapproval | Passed — edit revokes approval, old audio denied, synthesis race rejected |
| V12 | Reopen past meeting | Authorized documents, final transcript, approved outputs and own chat accessible | Passed — documents, transcript, private history and retrieval restore |
| V13 | Reuse previous actions | Organizer selects actions; system does not claim to know completion status | Passed (API) — only selected actions copied; no completion tracking |
| V14 | Switch interface to Arabic | RTL layout and mixed Arabic/English text render correctly | Partial — bilingual controls/RTL implemented; Computer Use permission blocked browser review |
| V15 | Download PDF/MP3 | Approved content, correct language and current version | Passed for format/access/version gates — PDF renders and valid local MP3; listening review pending |

## 9. Deployment decisions still open

These are follow-up decisions, not silently approved features:

- Permanent deletion permissions and retention periods for documents, transcripts, private chats and any raw audio.
- Whether raw meeting audio is stored at all.
- Administrator visibility into private content.
- Team membership changes affecting existing meeting access versus future invitations.
- TTS/search provider, approved external data handling, and production hosting.
- Account recovery, SSO implementation and organization-specific security requirements.
- File limits, OCR support and unsupported-document handling.
- Numeric quality/latency targets and supported concurrency.

## 10. Existing-platform review procedure

1. Obtain access to the existing platform or source when available.
2. Execute the requirements and scenarios using organizer, participant and administrator accounts.
3. Record evidence and mark each item Passed, Partial, Failed or Not applicable with a reason.
4. Prioritize gaps that block access isolation, document reading, capture, caption delivery or approval workflows.
5. Recheck affected scenarios after fixes. Keep government-deployment readiness separate from prototype feature completion.

Gap log template:

| Requirement / scenario | Actual behavior | Gap / required change | Priority | Evidence | Recheck result |
|---|---|---|---|---|---|
| Meeting access and organizer controls / V01–V02 | Public reads and first-join host assignment found | Enforce token identity, invitations, organizer-only mutations; no admin override | Critical | `tests/test_planner.py`, `tests/test_web_api.py` | Passed |
| Private questions / V08, V12 | Answers broadcast and history lost on restart | Per-account durable history, authenticated sockets, no question events | Critical | `tests/test_planner.py` | Passed |
| Agenda / V03, V13 | Drafts immediately visible; no review state | Draft/approved/needs-review states, organizer edits and selected reuse | High | `tests/test_planner.py` | Passed at API boundary |
| Presentation / V05 | No shared page state or authenticated source viewer | Local Office/PDF page rendering; shared presenter state; independent client browsing | High | API tests and `tmp/pdfs/preview.*.png` | Backend/render passed; browser review pending |
| Capture / V06–V07 | Stop ended the session | Pause/resume with timestamp offsets; separate end with draft summaries | High | Stub capture tests | Software passed; real audio unverified |
| Exports / V11, V15 | Public audio downloads and stale files still reachable | Authenticated approved-current downloads; unique audio versions; PDF; reject concurrent stale synthesis | High | API tests; rendered PDFs; local ffprobe checks | Passed, human listening pending |
| Training isolation | Train script fell back to all manifest splits; grouping could leak speakers | Refuse fallback/test training; audit official splits and connected speaker/source groups | High | `tests/test_training_guards.py` | Passed |
| External web / TTS | Providers and external-content policy not selected | Web-on explicitly unavailable; local MP3 default; external TTS requires deployment opt-in | Decision | Section 9; config and API guards | Open |
| Browser / RTL | UI code compiled but current revision not visually reviewed | Complete multi-account browser scenarios when Computer Use is granted | Verification | `cua.getApp` returned permissions not granted | Open |

## 11. Model inventory and training-data plan

| Component | Planned model/service | Role | Training approach |
|---|---|---|---|
| Local ASR | Multilingual **openai/whisper-small** (not small.en) | Original-language Emirati/MSA/English transcription | Compare original model with fine-tuned version using permitted Mixat audio/transcripts and consented meeting training data |
| Local LLM | **Qwen/Qwen3-4B**, quantized for inference where appropriate | Document-grounded agendas, MSA/English translation, private Q&A, structured bilingual summaries and actions | Prompting first; optional LoRA only after baseline evaluation and sufficient labeled examples |
| Local speaker diarization | **pyannote speaker-diarization-community-1**, provisional candidate from earlier proposal | Speaker 1/2 labels for mixed audio | No custom training planned; test local compatibility and label quality before adoption |
| TTS | Local **Chatterbox Multilingual** (MIT); external Arabic/English TTS API optional, provider not selected | Read approved summaries and export MP3, optionally in the organizer's own voice | Zero-shot cloning from a short consented reference first; fine-tune on the organizer's own scripted recordings (30–60 min per language) only if cloning falls short. Habibi-TTS's UAE checkpoint is a non-commercial (CC-BY-NC-SA) Emirati-accent alternative. Only the owner's own, consented voice |

These are planned components, not proof that the existing platform already uses them. Whisper transcribes; the LLM translates into the requested caption language. Speaker diarization and document extraction are separate supporting components.

### Mixat and additional data

**Mixat** supplies Emirati-English code-switched speech and transcripts for the ASR adaptation experiment. It is not, by itself, a complete meeting dataset or a training set for agenda generation, summaries, or TTS.

- [x] Retrieve the publisher-linked updated Mixat release; verify audio/transcripts and CC-BY-NC-SA-4.0 research-use terms. Deployment suitability remains separate.
- [x] Preserve Arabic and English transcript targets; remove only square-bracket annotation delimiters and repeated whitespace, without rewriting dialect into MSA.
- [ ] Check audio/transcript alignment, duplicates and normalization choices; keep a documented preprocessing script.
- [x] Preserve official train/test splits, audit source and PCM overlap, and document missing speaker IDs. No row-random development split.
- [ ] Supplement with consented scripted government-style meetings covering Emirati, MSA, English, language switching, noise, overlap and government terminology.
- [ ] Use non-sensitive sample policy/project documents paired with meeting scenarios for document and agenda tests.
- [ ] Keep training, validation and final test data separate. Use validation for settings/checkpoint selection; never tune on the final test set.
- [ ] Hold out entire meetings and speakers for the final meeting evaluation. If dataset speaker metadata is inadequate, report the limitation explicitly.
- [ ] Prepare human reference transcripts, speaker turns, translations, agenda topics, summary facts, decisions and actions for evaluation.
- [x] Benchmark original Whisper Small on the fixed 64-clip official test sample (WER 59.49%); pass short MPS feasibility tests before the full training run.
- [x] Complete one-epoch Whisper Small adaptation on M4 Max; record training settings and feasibility-run speed/memory. Full-run peak memory and concurrent inference capacity remain unmeasured.
- [x] Compare original and adapted ASR on the identical fixed 64-clip sample; record model/data revisions and training configuration. This ASR-only comparison does not establish downstream LLM quality.
- [ ] Extend evaluation to the full test set and realistic meetings, keeping downstream LLM settings fixed (section 15). Full test set done 2 October 2026 (section 15 step 2); realistic meetings remain open.

Fine-tuning success is an experimental outcome. Mixat does not replace evaluation on realistic meeting audio, and small training data may not improve all languages equally.

### Primary references

- Mixat official project: https://github.com/mbzuai-nlp/mixat
- Mixat official dataset: https://huggingface.co/datasets/MBZUAI/MIXAT
- Mixat paper: https://aclanthology.org/2024.sigul-1.26/
- Whisper Small model: https://huggingface.co/openai/whisper-small
- Qwen3-4B model: https://huggingface.co/Qwen/Qwen3-4B
- Diarization candidate: https://huggingface.co/pyannote/speaker-diarization-community-1

## 12. Implementation evidence — 1 October 2026

### Changes applied

- Every meeting read/write, source file, transcript, private-history read, PDF/MP3 download and websocket is scoped to the authenticated invited account. Administrator status does not bypass invitations or expose private chats. Websocket tokens are sent in the initial authentication message, not in URLs.
- Organizer rights derive from the scheduling account. Setup/document changes are restricted to pre-capture state. Cancellation retains the meeting; no permanent-delete API is exposed.
- All signed-in users can create teams. Subsequent rename, membership replacement and deletion remain admin-only. The existing invitation snapshot behavior is retained; membership changes do not retroactively grant meeting access.
- Main/supporting documents, replace/remove, agenda approval/invalidation and previous-agenda/action selection are implemented. Documents are locally extracted; retrieval is built lazily on the first model task. Office previews use LibreOffice; PDF previews use MuPDF. If conversion fails, the UI clearly labels a text fallback instead of claiming layout fidelity.
- Shared document/page state broadcasts to invited sockets. The client has independent browsing and Return to presenter. The room layout puts presentation and captions beside private chat.
- Pause/resume preserves transcript continuity; End meeting creates a bilingual draft. Original text, translations, corrections, extracted passages, presentation state, approvals and private history persist through an additive `meeting_records` table. Legacy records load their available transcript text and local document extraction without model downloads.
- Summary editors expose both languages, actions, owners and deadlines. Approval gates PDF and MP3. Text edits and transcript corrections invalidate approval and audio. Audio filenames are unique; old direct URLs cannot retrieve superseded audio. Concurrent edits during synthesis prevent publication of stale output.
- English/Arabic controls and RTL switching are implemented for the room, teams, dashboard, guide and common controls. Some administrative/help/error text still needs complete localization review. Browser visual verification remains pending.
- Inference resolves cached model paths only; embedding, LLM and ASR loading cannot fetch model weights during a meeting request. `scripts/download_models.py` is a separate explicit preparation command. All three configured model repositories were found in the local cache.
- Local macOS speech plus ffmpeg is the default MP3 route. The existing experimental Edge backend is retained behind `FULL_SIGHT_EXTERNAL_TTS_ALLOWED`; this is not a selection of an approved production TTS API. The web app does not retain raw capture audio while that policy is undecided. Consequently the existing recording-based diarizer is not presented as a verified live feature.

### Checks and reproducible evidence

- `python -m pytest`: **281 tests passed** in the final run. Model calls in API tests are stubbed; data and files use isolated temporary directories.
- `python -m ruff check full_sight tests scripts/download_models.py`: passed.
- Frontend `npx tsc --noEmit` and `npx eslint src`: passed.
- `npm run build -- --webpack`: production build passed for all routes. Default Turbopack failed to bind its CSS worker port under this environment; the supported webpack path verifies the production build.
- `tests/test_planner.py` covers the planner's authorization, privacy, approval, synchronization, persistence, cancellation and output-version contracts. `tests/test_training_guards.py` checks connected speaker/meeting groups and refuses splits without usable metadata.
- Generated Arabic/English Word and PowerPoint samples were extracted, converted locally and rendered. `tmp/pdfs/preview.docx.png` and `tmp/pdfs/preview.pptx.png` were visually inspected. These are simple fixture checks, not a document-reading-order benchmark.
- `tmp/pdfs/summary-ar.pdf` and `summary-en.pdf` were rendered and inspected. Arabic shaping and right alignment were checked. Sample local MP3 durations measured with ffprobe: English **4.25 s**, Arabic **6.48 s**. No human intelligibility score is claimed.
- Current browser visual checks could not run: native Chrome access reported **Computer Use permissions are not granted**. Prior UI screenshots/tests do not validate this revision.
- A cached-model smoke run generated two bilingual agenda items and bilingual summary topics/actions from a synthetic passage. Its initial correct budget answer was rejected because Qwen shortened a compound citation ID. Explicit numbered evidence labels fixed this without accepting invented citations: the rerun answered **fourteen million dirhams** and cited the supplied `smoke.txt (paragraph 1)` passage. This one example verifies execution, not model accuracy across meetings.
- Live checks after restart: frontend `/login` returned HTTP 200; backend `/api/sessions` without a token returned HTTP 401; the existing catalogue restored.
- Source and database backups were created in `/private/tmp/fullsight-plan-backup` before the update/restart.

### Dataset verification and remaining experiment work

The [official Mixat project](https://github.com/mbzuai-nlp/mixat) identifies a research dataset under CC BY-NC-SA 4.0, recommends Part 1 for training and Part 2 for testing, and points to updated transcriptions. The [MBZUAI/MIXAT dataset page](https://huggingface.co/datasets/MBZUAI/MIXAT) currently exposes a train split with audio, transcript, transliteration and translation fields; the visible schema does not provide speaker IDs. These two sources must not be assumed to be identical complete releases. The general loader refuses speaker-disjoint splitting without metadata. The subsequent training preparation follows the official project → PolyWER → `sqrk/mixat-tri` link, which provides both official partitions.

At the original planner audit, dataset download and ASR training had not been performed. The subsequent Mixat work is recorded below. Real Teams recording, bilingual human scoring and a realistic meeting capacity benchmark remain unperformed. External search/TTS providers, retention, speaker evaluation and production hosting remain the decisions recorded in section 9.


## 13. Mixat training run — 2026-10-01

- Downloaded `sqrk/mixat-tri` revision `ea2f4bbb3f2cc52bfbc7dfcc50cf1a27394f2eed`, linked by the official Mixat/PolyWER repositories.
- Prepared 3,722 train clips (32,282 seconds) and 1,584 test clips (21,106 seconds). Six exclusions are recorded in `data/mixat/provenance.json`. Official source splits and original mixed-language transcript targets are retained. Audio PCM duplicates and source overlaps across partitions were not found. Speaker IDs are unavailable; independent speaker-disjointness is not claimed.
- A two-update batch-2 MPS feasibility test and three-update batch-8 capacity test completed with finite loss. Batch 8 processed 24 clips in 10.77 seconds, including checkpoint overhead; observed step-boundary MPS driver memory reached 10.20 GB. These tiny checkpoints are compatibility tests, not evidence of quality improvement.
- [x] Completed the reproducible original-model evaluation → one-epoch training → adapted evaluation workflow. Configuration: Whisper Small revision `973afd24965f72e36ca33b3055d56a652f456b4d`, float32, batch 8, accumulation 1, learning rate 1e-5, warmup 25, seed 13. With no independently speaker-disjoint development set, this is a fixed-budget experiment without test-based checkpoint selection.
- Original-model baseline completed: normalized WER 59.49% (940 errors / 1,580 reference words), mean utterance CER 33.11%, 27.49 seconds of scoring. Both model evaluations use the same predeclared 64 evenly spaced official test clips. This is a sample benchmark, not full-test or meeting evaluation. The live app model is not switched automatically.
- [x] Confirm training completion: `data/experiments/mixat-whisper-small/status.json` records `state=completed` and `stage=complete`. Final checkpoint: `models/whisper-small-mixat`.
- [x] Save paired sample results in `data/experiments/mixat-whisper-small/comparison.json`: WER **59.49% → 32.91%** (26.58 percentage points; approximately 44.7% relative reduction), mean utterance CER **33.11% → 10.14%**. These are 64-clip results, not full-test or meeting results.
- Training safeguards: four targeted tests passed; Ruff passed. Actual MPS training and generation smoke checks passed. See `docs/MIXAT_TRAINING.md` for commands, provenance, resuming and limitations.

### Model activation — 2026-10-01

The one-epoch Mixat run completed, with WER 59.49% → 32.91% on the fixed 64-clip
sample. The trained checkpoint is now the active ASR default and is selected for
the existing unstarted meeting. Qwen3-4B-Instruct-2507-4bit is served locally via
vLLM Metal 0.30.0 at port 8020. Full Sight's live health confirms adapted ASR and
`llm_backend=vllm`; actual ASR transcription and bilingual Qwen generation ran.
See `docs/LOCAL_MODELS.md` and `activation.json` for configuration and evidence.
The summary smoke test exposed numerical drift in an English decision; it is
recorded as a quality limitation, not treated as a passed factuality check.

## 14. Completed follow-up work

These checks record completed implementation and bounded verification, not general model accuracy or deployment readiness.

- [x] Activate `models/whisper-small-mixat` as the default ASR and verify actual MPS transcription. Evidence: `docs/LOCAL_MODELS.md` and `data/experiments/mixat-whisper-small/activation.json`.
- [x] Install isolated vLLM Metal 0.30.0 and serve cached `mlx-community/Qwen3-4B-Instruct-2507-4bit` locally on port 8020; verify model discovery, bilingual generation and Full Sight integration. Restart script: `scripts/serve_qwen_vllm.sh`.
- [x] Document Qwen numerical failures: 14 million became 4 million and 26.5 became 6.5 in English decisions, including deterministic decoding. Evidence: `data/experiments/mixat-whisper-small/qwen-deterministic-smoke.json`. Identifying the failure is complete; fixing it remains open.
- [x] Refresh navigation, dashboard, shared controls, scheduling dialog and responsive Arabic/English layouts. Evidence: `docs/UI_DESIGN.md`.
- [x] Complete scoped desktop/mobile and Arabic RTL browser checks using fixture API data, including search, filters, navigation and scheduling dialog. TypeScript, ESLint and Webpack production build passed. This supersedes the initial browser-access block for these checks; live multi-account room behavior remains unverified.
- [x] Remove duplicate dashboard scheduling controls; retain the sidebar scheduling entry point.
- [x] Exclude administrator accounts from the invite picker and team-expanded invitations; reject explicit administrator invitations in the backend. Evidence: `tests/test_invitation_eligibility.py` and scoped browser checks. Administrator account management remains available.
- [x] Remove “Prototype limits” from both language versions of the user guide. Research limitations remain documented here and in model documentation.
- [x] Add vLLM integration and token-only Whisper generation regression checks; targeted backend tests and Ruff passed. Evidence: `tests/test_vllm_backend.py`. These tests do not establish linguistic accuracy.

- [x] 2 October 2026: meeting creation became its own page (`/meetings/new`). With documents, the meeting stays a private organizer-only draft until the reviewed agenda is confirmed. Agenda items are now 3–4 word bilingual titles without explanations; organizers can remove items or ask the AI to rewrite the agenda. Entering a meeting opens a full-screen presentation room (`/meetings/{id}/room`) with captions overlaid on a black band. Evidence: `tests/test_meeting_drafts.py`, live Qwen agenda/rewrite checks. The agenda prompt changed after the baseline freeze; agenda evaluation must use the current prompt hash.

- [x] 2 October 2026: fixed a live-caption defect. On the transformers ASR path, which has no word timings, continuous speech without a pause of about 1 s was trimmed from the window before it was committed. Replaying 3 development episodes as continuous audio, the old path lost about 96% of the words (episode 1: WER 97.3%, 2,224 of 2,312 words deleted). A new utterance mode decodes each complete utterance once at a pause, or cuts at the quietest point after 20 s. Live WER is now 35.6% pooled, about 2–3 points above per-clip decoding. Evidence: `scripts/eval_streaming.py`, `data/experiments/dev/streaming.jsonl`, `tests/test_streaming.py`.
- [x] Development comparison of zero-shot Whisper Large-v3: pooled live WER 28.7% vs 35.6% for the fine-tuned Small. Large-v3 is better on Arabic-only clips (25.6% vs 33.1% per-clip WER) but recovers fewer English words (27% vs 68%). Decision on 2 October 2026: keep the fine-tuned Small. Fine-tuning Large-v3 on Mixat remains an option.

## 15. Next-session checklist — evaluation and report

**Start with steps 1–2. Prepare meeting recordings while the benchmark runs. Additional training should follow error analysis.** All tasks below remain open; the completed sample benchmark does not replace them.

### 1. Freeze a reproducible baseline

- [x] Create a dated experiment manifest preserving checkpoint paths/hashes, model/data revisions, prompts, decoding settings, dependency versions, hardware, precision and current results. Evidence: `data/experiments/baseline-2026-10-02/freeze.json` (`scripts/freeze_baseline.py`).
- [x] Preserve original/adapted checkpoints and current Qwen configuration; record reproducible run commands. The freeze hashes both Whisper checkpoints (original revision `973afd24…`), the Qwen revision `50d42775…`, server launcher, prompts and both environments.
- [x] Define metrics, normalization, comparison conditions and acceptance criteria before final evaluation. Keep development examples separate from final test examples. Declared in `docs/EVALUATION_PROTOCOL.md` before any full-test result; its hash is in the freeze.

### 2. Complete the ASR benchmark

- [x] Evaluate original and adapted Whisper on all **1,584 prepared official test clips**, using identical audio, decoding and normalization. Do not tune on this test set. Corpus WER **66.26% → 27.63%** (float32), ΔWER −38.63 pp, episode-bootstrap 95% CI [−47.87, −29.14]; corpus CER 42.89% → 10.88%. Adaptation meets the predeclared improvement criterion. Evidence: `data/experiments/full-test/RESULTS.md`.
- [x] Compare deployed **float16 MPS** inference with the earlier **float32** configuration on identical clips. Adapted ΔWER −0.01 pp, CI [−0.04, 0.03]; original 0.02 pp, CI [−0.93, 0.83]. Both are within the predeclared ±1 pp equivalence margin.
- [x] *Scoring correction, 25 October 2026:* `normalise_for_scoring` kept Arabic punctuation (، ؛ ؟), which sits inside the Arabic Unicode block it preserved, so a comma attached to a word counted as a substitution. The protocol already required punctuation removal; the code now does it. All saved runs were rescored from their stored hypotheses (`scripts/rescore_asr.py`, no model re-run) and both RESULTS.md files regenerated. Every condition's WER fell 4–7 pp; rankings, adaptation conclusions and the precision equivalence are unchanged. Earlier figures (e.g. 70.43% → 34.14%) are superseded.
- [x] Save per-clip references/predictions, substitutions/deletions/insertions, corpus WER, corpus CER and mean utterance CER; label aggregation explicitly. Per-clip JSONL per condition in `data/experiments/full-test/`. The 64 sample clips reproduce the earlier float32 hypotheses exactly (64/64 for both models).
- [x] Report paired confidence intervals, runtime, real-time factor (processing time / audio duration) and peak memory. Resample whole meeting/source groups when known; document independence limitations when metadata is unavailable. Clip and 14-episode bootstrap CIs; adapted float16 RTF 0.026, median/p95 0.35/0.47 s per clip, sampled MPS driver memory 1.31 GB (single stream, idle machine).
- [ ] Analyze Arabic-heavy, English-heavy and code-switched speech, names, technical terms, numbers and dates. Do not claim dialect-specific performance without suitable reference labels. *Partial:* label/script/number breakdowns and token recall done (English-token recall 10.2% → 66.4%; runaway clips 56 → 1). Names, technical terms and dates need manual annotation. Only 2 English-heavy clips exist; no MSA/pure-English test clips.

### 3. Build an independent meeting evaluation set

- [ ] Prepare an initial **12–20 short consented or scripted recordings** covering Emirati Arabic, MSA, English, switching, noise, microphone distance, remote Teams voices and overlap. Describe this as a pilot.
- [ ] Separate development and final evaluation meetings; hold out entire speakers and meetings where feasible and document exceptions.
- [ ] Create human reference transcripts, speaker turns, key facts, decisions, action items, owners and deadlines. Add non-sensitive supporting documents for agenda/document-Q&A evaluation.
- [ ] Document consent, permitted access, recording retention, preprocessing and exclusions before collection.

### 4. Improve Qwen factual reliability on development data

- [ ] Link summary decisions and action items to transcript evidence and timestamps; make references navigable for reviewers.
- [ ] Check names, amounts, dates and deadlines against supporting evidence; flag mismatches for review. Keep organizer approval mandatory.
- [ ] Compare current summarization against evidence-linked prompting and numerical validation using fixed development examples. Keep observed numerical failures as regression cases, not untouched final-test evidence.
- [ ] Test long meetings for facts near the beginning, middle and end; preserve evidence references if chunking is introduced.
- [ ] Verify missing owners/deadlines remain “Not specified” and unsupported questions receive appropriate limitations rather than invented answers.

### 5. Evaluate the complete pipeline

- [ ] Summarize each final evaluation meeting using **human reference transcripts**, **original Whisper transcripts** and **adapted Whisper transcripts**, keeping Qwen model, prompts and decoding identical.
- [ ] Score supported-claim precision, important-fact recall, unsupported claims and critical-field errors; measure action extraction precision/recall/F1 and owner/deadline accuracy.
- [ ] Use two bilingual reviewers where feasible, a written rubric and blinded system labels; record agreement and resolve disagreements. Assess Arabic–English contradictions, omissions and meaning preservation.
- [ ] Evaluate document extraction/reading order, agenda coverage/source grounding and answerable/unanswerable Q&A with supporting-evidence accuracy.
- [ ] If speaker attribution is enabled, measure diarization error rate with overlap handling and scoring tolerance stated. Evaluate TTS intelligibility and approved-text faithfulness if included in the report.
- [ ] Treat ROUGE and semantic similarity as supplementary metrics; valid JSON and textual similarity do not establish factual correctness.

### 6. Verify live performance and usability

- [ ] Measure median/p95 original and translated caption delay, summary time, real-time factor, peak memory and failures on the actual machine. State cold/warm conditions, meeting length and concurrent load.
- [ ] Test host/remote audio, noise, overlap, pause/resume and long meetings; measure missing speech, echo and duplicate segments.
- [ ] Exercise model unavailability/recovery, restart persistence, invitations, permissions, approval invalidation and exports in the live platform. Include multi-account presentation and Return to presenter checks.
- [ ] Review model availability/progress/retry messages, draft/approved states and evidence navigation; implement missing controls and verify them.
- [ ] Run representative user tasks; record completion rate, time, errors and feedback, including Arabic/mobile use. Complete localization review.

### 7. Maintain report evidence and choose further improvements

- [ ] Keep a dated experiment log with research question, configuration, data split, commands, metrics, raw outputs, human-scoring rubric, findings and limitations.
- [ ] Prepare baseline/adapted result tables, error-category analysis, pipeline comparisons and representative successes/failures.
- [ ] Explicitly report the current 64-clip scope, unavailable speaker IDs, pending full-test/meeting evaluation, precision differences and Qwen numerical errors. Revise limitations only when new evidence resolves them.
- [ ] Distinguish software correctness, model quality and usability evidence; successful serving and smoke generation are not accuracy benchmarks.
- [ ] Select additional training data, model changes or capacity improvements from development-set error analysis; keep final test data out of those decisions.

Suggested report question: **Does Mixat adaptation improve Arabic–English meeting transcription, and does that improvement lead to more accurate bilingual summaries and action items?**

Evaluation references:

- [Hugging Face ASR evaluation](https://huggingface.co/learn/audio-course/en/chapter5/evaluation): WER/CER and normalization.
- [QAFactEval](https://aclanthology.org/2022.naacl-main.187/): factual consistency evaluation; applicability to this bilingual setting requires validation.
- [NIST meeting evaluation](https://www.nist.gov/publications/rich-transcription-2004-spring-meeting-recognition-evaluation): transcription and speaker segmentation as separate evaluation tasks.
