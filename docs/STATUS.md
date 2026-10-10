# Planner update — 1 October 2026

The current implementation and verification evidence are in `../planner.md`,
section 12. The historical observations below predate that review. In particular,
first-join host assignment, public meeting reads, broadcast Q&A, and stop-as-end
have been replaced. Interrupted capture now restores as paused; transcripts,
extracted passages and private histories are durable.

Current automated checks use model stubs and do not establish model accuracy.
The current UI could not be visually inspected because Computer Use permission
was unavailable. Earlier browser verification below does not verify this revision.

---

# Status

## Verified working

Every stage below was run end to end on this machine (M4 Max, 36 GB) against the
generated demo meeting, not just written.

- **Document ingest** — `.docx` (headings, tables), `.pdf` (per-page, OCR
  fallback), `.pptx` (shapes, tables, notes), `.txt`/`.md`. Locators survive
  chunking, so every citation resolves to a page or slide.
- **Cross-lingual retrieval** over documents and committed transcript in one
  index. An Arabic question retrieves an English passage without a translation
  step.
- **Bilingual agenda** with source citations; editable, and edits marked.
- **Audio capture** — file replay, microphone, loopback, and mic+loopback mixed.
- **Streaming transcription** with the local-agreement commit rule, silence gate,
  hallucination filter and loop collapse.
- **Per-participant caption language**, translated lazily and cached per segment.
- **In-meeting QA** that cites evidence or declines. Both deliberately
  unanswerable demo questions were correctly declined.
- **Diarization** wired and degrading cleanly while the model is ungated (below).
- **Bilingual summary → human approval → audio**, gated at the TTS boundary.
  Synthesis before approval is refused; editing withdraws approval.
- **Web application** — a Next.js 16 frontend (App Router, TypeScript,
  Tailwind v4) running as its own service against the Python API. Real routes,
  so every page has its own URL and Admin is genuinely a separate page:
  `/login`, `/dashboard`, `/calendar`, `/admin`, `/guide`, `/meetings/[id]`.
  A persistent left sidebar carries navigation, "+ Schedule meeting", and the
  signed-in identity.
- **Authentication and roles** — username and password, with scrypt hashes
  (per-password salt, parameters stored with the digest) and stored bearer
  tokens so signing out or deleting an account revokes access immediately
  rather than at expiry. Administrators are routed to `/admin` on sign-in,
  everyone else to `/dashboard`. Identity comes from the token on every
  request, so a caller can no longer name themselves an admin — which the
  earlier self-declared-account model allowed.
- **Accounts and teams** — admins create the accounts people sign in with and
  the teams that group them. Scheduling a meeting for a team invites every
  member at once; membership is copied in at that moment, so changing a team
  later never rewrites who was invited to a meeting that already happened.
- **Persistence** — SQLite via SQLAlchemy. The meeting catalogue, accounts,
  teams, agendas and summaries survive a restart. Live runtime state
  deliberately does not: websocket listeners, capture threads and the rolling
  ASR buffer die with their process, so a meeting reloaded from disk comes back
  `ended` rather than claiming a stream that no longer exists.
- **Scheduling** — one dialog covering date/time, a free-text place, a team or
  individual invitees, and document attachment: files picked there are uploaded
  and indexed as the meeting is created, with a visible indexing status, so the
  agenda and Q&A can use them immediately.
- **Meeting page** — agenda and summary readable in English or Arabic (with
  audio once synthesized) without joining, and a room entered on demand with
  live WebSocket captions, per-participant caption language, grounded Q&A,
  speaker mapping and the summary workflow. Host-only actions are enforced in
  the route, not the UI.

  Verified with 258 backend tests and a real headless-Chromium run (Playwright,
  31 checks) driving actual clicks across both services: sign-in and role
  routing, a member being refused `/admin`, creating accounts and a team,
  scheduling for that team and seeing every member invited, and persistence
  across a genuine backend restart. That browser pass caught four real defects
  static checks missed — a `<label>` wrapping a whole checkbox group (invalid,
  and it broke click-to-focus), Tailwind v4 token syntax that silently rendered
  the app unstyled, accounts creatable with no password (and so unusable), and
  the Next.js dev badge covering the sign-out control.
- **Evaluation** — WER/CER by variety, speaker assignment error, extraction
  accuracy, citation support, latency, RTF; manifest loader with split-integrity
  checking; two-arm runner that skips a missing arm with a clear message.
- **Fine-tuning script** with group-disjoint splits, from Mixat or a local
  manifest. Written and importable; **not yet run** (no corpus).
- 258 backend tests, no model downloads, ~25s. `ruff check` clean;
  the frontend passes `tsc --noEmit` and `eslint` clean.

## Measured baselines (demo meeting, 68s, whisper-small via MLX)

Numbers from the TTS demo meeting, so they describe the **pipeline**, not Emirati
speech. They are here as a smoke-test reference, not a result.

| | |
|---|---|
| Overall WER | 0.103 |
| MSA WER / CER | 0.167 / 0.060 |
| English WER / CER | 0.068 / 0.063 |
| Real-time factor | 0.05–0.31 (decode only / full loop) |
| Caption latency, real-time replay | median 1.47s, p90 3.56s, max 4.59s |
| Translation CER (ar / en) | 0.211 / 0.188 |
| Unanswerable questions correctly declined | 2 / 2 |

CER below WER on Arabic is the expected affix effect, and the reason both are
reported.

## Not done

**The evaluation corpus.** The critical path. Code is ready; annotated data is
not, and every number in the report depends on it. Needed: consented or scripted
multilingual meeting recordings with verbatim transcripts, speaker turns,
`variety` labels, translations, decisions and actions.
`scripts/make_demo_meeting.py` produces a TTS stand-in for the plumbing only — it
has none of the dialect, overlap, disfluency or channel noise the real evaluation
must measure, and its Arabic is MSA, not Emirati. The `emirati` and
`code_switched` columns are empty for exactly that reason.

**Diarization access.** Installed and wired, but
`pyannote/speaker-diarization-community-1` is gated. One-time fix: accept the
terms at https://huggingface.co/pyannote/speaker-diarization-community-1 (you are
already logged in locally, so no token needs setting). Until then the meeting runs
with unlabelled captions — verified, not assumed.

**OCR.** Code path written and tested against the non-scanned route, but
`tesseract` is not installed here, so `/api/health` reports `ocr_available:false`.
`brew install tesseract tesseract-lang` enables it. Scanned-PDF extraction is
therefore unverified.

**Mixat training.** The official Mixat/PolyWER repositories link to
`sqrk/mixat-tri`, with official train/test partitions and a CC-BY-NC-SA-4.0
license. A two-update Whisper Small MPS feasibility run passed on 2026-10-01.
See [MIXAT_TRAINING.md](MIXAT_TRAINING.md) for the pinned release, fixed-epoch
experiment, live status location, and speaker-metadata limitations. A feasibility
checkpoint alone does not establish an ASR quality improvement.

**Teams integration proper.** Loopback capture works, but the host starts and
stops capture by hand and participants join the Full Sight session separately from
the Teams meeting. A real integration needs the Teams SDK or a bot.

**Live diarization.** Post-meeting only, deliberately — Community-1 needs the
whole signal to cluster consistently, and relabelling captions mid-meeting would
be worse than leaving them unlabelled.

**Transport security.** Sign-in is real now — passwords are scrypt-hashed and
identity comes from a server-issued token — but the API runs over plain HTTP on
loopback. A token is therefore only as protected as the machine it sits on, and
nothing here is safe to expose beyond localhost without TLS in front of it.
Within a meeting, the host check still works off the per-meeting participant id
rather than the account token; that is runtime identity, not a login, and it
stays cooperative.

**Annotation tooling.** No interface yet for the bilingual annotators to score
translation meaning, answer correctness or summary accuracy. Currently a
spreadsheet exercise over `results.json`.

## Known limits worth stating in the report

- **Translation CER penalises acceptable paraphrase.** "Good morning" came back as
  «السَّلام عليكم» against a reference of «صباح الخير» — a fine translation scoring
  0.18. This is precisely why §4 asks bilingual annotators to judge *meaning*; the
  automatic figure is a regression check, not a quality measure.
- **LLM output varies between runs** at `llm_temperature=0.2`. One demo run
  answered "Who is preparing the revised budget document?" and the next declined
  it. Report a mean over repeats, or set temperature to 0 for the record.
- **Whisper Small translates instead of transcribing** unless the task is pinned,
  and mis-routes short turns across languages even when it is ("Let us start" came
  back as «لنبدأ»). This is the phenomenon the adapted arm is meant to improve, so
  it belongs in the error analysis rather than being tuned away.

## Suggested order

1. Accept the pyannote licence (one click) and `brew install tesseract
   tesseract-lang`. Closes the two verified gaps in minutes.
2. Record and annotate two or three meetings. Everything else is guesswork until
   this exists.
3. Run the baseline arm; confirm the metrics read sensibly on real speech.
4. Secure Mixat; train the adapted arm; run both.
5. Tune `chunk_seconds` and `retrieval_min_score` on that data, not by feel.
6. Build the annotation sheet for the human half.
7. Then, if time allows, the Teams integration.
