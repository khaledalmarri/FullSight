# Evaluation protocol — declared before full-test results

Declared 2 October 2026, before any full-test-set result was computed (planner §15 step 1).
The frozen configuration is `data/experiments/baseline-2026-10-02/freeze.json`.
Changing anything below after results are seen must be recorded as a deviation, with its reason.

## Research question

Does Mixat adaptation improve Arabic–English transcription? Then, on meeting data: does that
improvement lead to more accurate bilingual summaries and action items?

## Data roles

| Role | Data | Use |
|---|---|---|
| Training | Mixat official train (The Direction), 3,722 clips | Already used once; no further tuning planned on this run |
| ASR final test | Mixat official test (Think With Hessa), 1,584 clips, 14 episodes | Scored once per condition; never used to select settings |
| Development | Meeting pilot development recordings (step 3); Qwen numeric regression cases | All prompt, validation and model-change decisions |
| Meeting final test | Held-out meeting pilot recordings (step 3) | Scored once after development decisions are frozen |

The 64-clip sample is part of the Mixat test split. It is reported for continuity, not as separate evidence.

## ASR conditions and comparisons

Conditions: original `openai/whisper-small` and adapted `models/whisper-small-mixat`, each at
float32 and float16 on MPS. Every condition uses identical audio, greedy decoding (1 beam, no sampling),
max length 448, automatic language detection, the transcribe task and the same normalisation.

1. **Primary:** adapted vs original at float16 (deployed precision), corpus WER.
2. Adapted vs original at float32 (continuity with the 64-clip sample).
3. float16 vs float32 for each model (precision effect).

## Metrics and normalisation

- Normalisation: `normalise_for_scoring` (lowercase, punctuation removed, Arabic orthography folded,
  whitespace collapsed), applied identically to reference and hypothesis.
- **Corpus WER** = total S+D+I / total reference words. This is the headline. S, D and I are reported separately.
- **Corpus CER** on normalised text with spaces removed. Mean utterance CER is also reported, labelled as such.
- Runaway clips (insertions exceed reference words) and empty hypotheses are counted.
- Paired 95% bootstrap CIs (10,000 iterations, seed 13) on the difference, by clip and by **episode**.
  The episode CI is the one cited, because clips within an episode share speakers.
- Runtime: real-time factor (processing seconds / audio seconds), median and p95 per-clip seconds,
  sampled MPS driver memory. These are single-stream, idle-machine measurements, not live latency.
- Breakdowns: dataset language label (Arabic / code-switched; no MSA or pure-English test clips exist),
  reference script composition, number-containing clips, and bag-of-words Arabic/English token recall.

## Decision criteria

- Adaptation is reported as an improvement only if the episode-level 95% CI of the primary ΔWER lies
  entirely below zero. Otherwise it is reported as inconclusive or worse, as the data show.
- float16 is considered equivalent for deployment if its episode-level CI of ΔWER against float32
  lies within ±1 percentage point. Otherwise the difference is reported and the deployed precision is reviewed.
- No numeric "good enough" WER target is set for the product. Those targets come from the meeting pilot (planner §7).

## Meeting pipeline (steps 3–5), declared now and refined only on development data

- Summaries from human-reference, original-Whisper and adapted-Whisper transcripts, with Qwen
  model, prompts and decoding fixed between the three.
- Supported-claim precision, important-fact recall, unsupported claims, critical-field (name, amount, date,
  owner, deadline) errors, action precision/recall/F1, and owner/deadline accuracy.
- Two bilingual reviewers where feasible, a written rubric, blinded system labels, and agreement reported.
- ROUGE and semantic similarity are supplementary only.

## Deviations

- **2 October 2026 — development episodes carved from the Mixat test split.** To make live-path and
  model decisions without touching the final test, `ThinkWithHessa_1`, `_2` and `_3` (228 clips,
  lowest episode numbers, chosen before looking at results) are now *development* data. The
  full-test results already reported are unchanged. Any later final Mixat result must be reported on
  the remaining 11 episodes only, and decisions use `data/experiments/dev/`.
