# Architecture

## The shape of it

```
 documents ──▶ ingest ──▶ chunks ──┐
 (.docx/.pdf/.pptx, OCR)           │
                                   ├──▶ PassageStore ──▶ agenda
 audio ──▶ AudioSource ──▶ ASR ────┤    (one index)     ──▶ Q&A (cited or declined)
 (file / mic / loopback / mixed)   │
                    │              └──▶ committed transcript segments
                    │                        │
                    ├── latency samples      ├──▶ translation (per participant, cached)
                    │                        ├──▶ diarization ──▶ speaker mapping
                    └── recording ───────────┘                     (asserted)
                                             │
                                             └──▶ summary ──▶ approval ──▶ TTS
```

`MeetingSession` owns all of it. The web layer is a thin shell over that object;
`scripts/demo.py` drives the same object with no web layer at all, which is how the
pipeline stays testable.

## Decisions that shape the code

### ASR runs once per meeting, not once per participant

Participants each choose a Caption language, but recognition happens one time on
the host's stream. Language choice is a *render* decision: the server sends every
segment as `{original, ar, en}` and the client picks. Translations are computed
lazily, cached on the segment, and only for languages someone is actually reading
— so a monolingual meeting pays nothing, and switching language mid-meeting
repaints from data already held.

### Captions must not flicker, and Whisper is an offline model

Whisper wants a window of audio and will rewrite its own output when more arrives.
Something has to decide when text is settled.

A **time boundary does not work**, and it is worth saying why, because it is the
obvious design. "Commit whatever ends before now minus N seconds" fails in both
directions: re-decoding the same audio yields segments whose boundaries move by a
few tens of milliseconds, so the same words are committed repeatedly; and a
segment that reaches the end of the buffer — which is where speech usually is —
never falls before the boundary, so it never settles at all. Both failures were
observed before this was replaced.

What is used instead is **local agreement** (LocalAgreement-2). The buffer of
uncommitted audio is re-decoded each tick, and the longest prefix on which two
consecutive decodes agree, word for word, is treated as stable. Agreement across
decodes *is* the evidence that more audio will not change the text. Agreed words
are committed; the rest is shown as a provisional caption.

Three details make it work:

- **The committed frontier is separate from the buffer start.** The buffer keeps
  `asr_context_seconds` of already-committed audio so Whisper still hears each
  word's onset; `_committed_upto` is what prevents that audio being transcribed
  twice. Cutting the buffer at the frontier instead — an earlier version did —
  clipped onsets and made Whisper splice fragments into neighbouring words.
- **Words are judged by midpoint, not end time.** Whisper's word boundaries jitter
  between decodes, and an end-time test lets a word through twice.
- **Words accumulate into sentences before being emitted.** A caption that appears
  one word at a time is unreadable, so segments break on sentence-final
  punctuation, or on length when a speaker runs on without it.

`commit_seconds` survives only as a safety net: if two decodes keep disagreeing
and the buffer fills, words older than that boundary are committed anyway so the
stream always makes progress.

Committing costs one extra tick by construction, since agreement needs two
decodes. That delay is inside the measured latency rather than excluded from it —
each committed segment stamps `first_audio_at`, the wall clock when the audio at
its end arrived.

Three guards sit on the path. An RMS gate skips silent ticks: on a real meeting
stream most ticks are silence, and decoding them spends the latency budget for
nothing. A hallucination filter drops Whisper's silence artefacts (subtitle
boilerplate, very low logprob, whole-segment loops) at the decode. A
language-agnostic loop collapse catches a phrase repeated back to back *inside*
otherwise good speech, which the whole-segment check misses. All three matter
because text that reaches the transcript gets indexed and can be cited as
evidence in an answer.

### The decode context prompt is an ablation, not a detail

Settled text is fed back as Whisper's `initial_prompt`, which keeps terminology
and — more importantly here — script choice stable across buffer boundaries.
Turning it off on the demo meeting makes output measurably worse: Arabic comes
back romanised ("Ladeina 3 bunoudin ala jadwal il aamal") and decoder loops
appear. It also cuts the other way, since an English prompt biases the decoder
toward English on a following Arabic turn, so it is switchable
(`FULL_SIGHT_ASR_CONTEXT_PROMPT=false`) and belongs in the experiment.

The task is pinned to `transcribe` on both backends. Left unset, an English
context prompt makes Whisper *translate* Arabic speech instead of transcribing
it — which silently destroys the code-switching the project exists to measure.
This was observed, not hypothesised.

### Two ASR backends, because the two arms want different runtimes

MLX gives Metal-accelerated inference for the unmodified baseline. A local
fine-tune produces transformers weights, so the adapted arm runs there.
`load_asr(condition)` resolves the pair, and `ASRResult.condition` travels with
every segment — results cannot be attributed to the wrong arm.

### One index over documents and transcript

An in-meeting question may be answered by an uploaded brief, by something said ten
minutes ago, or by neither. The third case has to be *detectable*, so both kinds
of evidence live in one store and the answer path can find nothing above
`retrieval_min_score` and say so.

Retrieval is cross-lingual by construction: multilingual-e5 places an Arabic
question and an English passage in one space, so there is no query-translation
step to go wrong.

Exact cosine search over a flat matrix, not an ANN index — a few thousand chunks
cost well under a millisecond here, so an approximate index would add a
dependency and a recall caveat while saving nothing measurable.

### "Unavailable" is a first-class answer

The QA prompt asks for it explicitly, `Answer.available` carries it, and the UI
renders it differently. A model given no way to decline will invent. Two further
checks sit behind it: a citation naming a passage id that does not resolve is
dropped rather than displayed, and an answer claimed as available with no
resolvable citation is downgraded to unavailable. An unopenable citation is worse
than none.

### An account is not a voice

Diarization yields anonymous labels. `SpeakerRegistry` maps them to accounts only
when a human asserts it, stores `asserted by <who>`, and never overwrites
`segment.speaker` — overwriting would destroy the diarizer's output and make
speaker-assignment error unmeasurable after a remapping. Insufficient overlap
leaves a segment unlabelled rather than guessing: in a meeting record a wrong
attribution costs more than a missing one.

Diarization runs after the meeting, over the saved recording. Community-1 needs
the whole signal to cluster speakers consistently, and relabelling captions
mid-meeting would be worse than leaving them unlabelled.

### Audio leaves the device only after a human says so

`synthesise()` refuses unapproved text, and the check lives in the TTS module —
the boundary that actually egresses — not in the UI where it could be bypassed.
Editing a summary resets approval and clears any generated audio.

### 36 GB, held one model at a time

`sequential_models` makes loading the LLM evict the ASR weights first, and the
eval runner releases each arm before loading the next.

## Adding a stage

New retrievable source: produce `Passage` objects with a `locator` and call
`store.add`. Everything downstream — agenda, QA, citations — works unchanged.

New audio input: implement `frames()` and `close()`, register it in `open_source`.
Nothing upstream changes; that is what the abstraction is for.

New LLM task: add the prompt to `llm/prompts.py`, the function to `llm/tasks.py`,
return a typed object carrying citations.
