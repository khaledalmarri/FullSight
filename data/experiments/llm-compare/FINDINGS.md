# Qwen3-4B vs Gemma 4 — development screening, 17 October 2026

Run: `python scripts/compare_llms.py` (table: `REPORT.md`, per-item outputs: `<model>.json`).
All models ran Full Sight's production prompts and functions under MLX 4-bit, same
retrieval, temperature 0.2; summaries repeated 3× and averaged.

**Scope.** 24 questions, 3 short code-switched transcripts, 15 Emirati sentences, all
written by the developer against fictional documents. One or two items separate most
rows, so treat small gaps as ties. The translation gap is the most consistent signal.
Confirm on the meeting evaluation set before the final choice.

## What the numbers say

| | Qwen3-4B | Gemma 4 E2B | Gemma 4 E4B | Gemma 4 26B-A4B |
|---|---|---|---|---|
| Document Q&A | 94% | 83% | 89% | 94% |
| Summary: actions found | **91%** | 94% | 64% | 73% |
| Summary: owners right | 74% | 86% | **100%** | **100%** |
| Unsupported numbers / run | 0 | 2 ("18" → "eight") | 0 | 0 |
| Translation chrF EN / MSA | 64.9 / 61.0 | 84.7 / 59.2 | 76.5 / 68.7 | 74.8 / **72.2** |
| Translation answered in wrong language | 0 | 2 / 15 | 0 | 0 |
| Seconds per caption translation | 0.30 | 0.24 | 0.36 | 0.43 |
| Peak memory | 3.5 GB | 3.5 GB | 5.2 GB | 15.5 GB |

- **Emirati dialect**: Qwen misread "لين الحين" (until now) as a name ("Lin is
  currently in charge"). All Gemma models translated it correctly.
- **Gemma E4B/26B drop vague, ownerless actions** ("someone should follow up the
  advisory group"). That is the main thing Qwen does better.
- **Gemma E2B** is fastest but changed a figure in every summary run and twice
  returned English when asked for MSA. Not suitable.
- No model fell for the corrected-figure trap (7.5 → 7.9) or reported the deferred
  Falcon decision as made.

## Fixes made while running this (they changed every model's scores)

1. Q&A citations written as `<1>` (Qwen) or `file, p. 2` (Gemma) were discarded and the
   answer replaced by "not available"; Qwen's Q&A went from 11% to 94% after the fix.
   This bug also affected the live app.
2. The summary number checker read inline timestamps `[01:42]` as figures and did not
   know ordinals ("المرحلة الثانية", "الخامس عشر"); both fixed.
3. Arabic PDF lines are now extracted in reading order (numbers no longer displaced).

## Open

- The Arabic question about expected annual return fails for every model: a retrieval
  miss, not a model difference.
- Gemma's missing ownerless actions may respond to one prompt line ("include actions
  with no owner"); test on development data before the final freeze.
