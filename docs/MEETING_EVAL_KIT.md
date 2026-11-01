# Meeting evaluation kit

Everything needed to build the pilot meeting set (planner §15 step 3) and run
the three-arm pipeline comparison (step 5) with `scripts/eval_pipeline.py`.

The research question: does adapting ASR to Emirati speech make the *meeting
outputs* more reliable? Mixat answers the ASR half. This set answers the
downstream half, so it has to look like real meetings: documents, decisions,
owners, deadlines, numbers, remote voices.

---

## 1. Before recording: consent and ethics

Check with your supervisor whether the university requires ethics approval for
recording volunteers. Collect a signed form from every speaker **before**
recording. Template (adapt names and dates):

> **Consent to record — Full Sight research pilot**
>
> I agree to take part in a scripted meeting recording for the Full Sight
> research project (MAAI, [university]), led by [name, email].
>
> - **What is recorded:** my voice during a scripted meeting of about 5–10
>   minutes. No video.
> - **Purpose:** testing speech recognition and meeting summaries for research only.
>   Not used to train commercial products.
> - **Who can access it:** the researcher, the supervisor, and up to two
>   reviewers who score the outputs. It is not published. Short anonymised
>   transcript excerpts may appear in the report.
> - **Storage:** on the researcher's encrypted laptop. Deleted by [date, e.g.
>   end of semester + 6 months].
> - **Withdrawal:** I can withdraw at any time before [date] by emailing [email],
>   and my recordings will be deleted.
> - Script content is fictional. I will not share real confidential information.
>
> Name: ________ Signature: ________ Date: ________
> Speaker code (filled by researcher): S__

Keep signed forms separate from the audio. Data files only ever hold speaker
codes (S01, S02…), never names.

---

## 2. Design the set (12–20 meetings)

| Dimension | Aim for |
|---|---|
| Language | Emirati-only, MSA-only, English-only, and code-switched; most meetings mixed |
| Speakers | ≥ 6 people; 2–4 per meeting |
| Length | 5–10 min each |
| Content per meeting | ≥ 2 numbers/amounts, ≥ 1 date or deadline, ≥ 1 named entity from the document, ≥ 1 decision, 2–3 actions (some with owner+deadline, **some without**) |
| Conditions | quiet, some background noise, near/far mic, at least 4 with a remote voice over Teams through speakers, at least 2 with brief overlapping speech |
| Documents | one short non-sensitive document per meeting (mock policy, project brief, budget sheet) that the meeting discusses |

**Split before you see any result:**
- `dev`: about one third of the meetings. Use these for any tuning: prompts, thresholds, glossary.
- `test`: the rest. Touch these once, for the final numbers.
- Put at least two speakers **only** in test. Write down the split in `manifest.jsonl`
  and do not change it afterwards. If a speaker has to appear in both splits, note it
  as a limitation.

### Script template

```
Meeting m07 — Hosting procurement review          split: test
Document: m07/docs/hosting_brief.pdf
Speakers: S03 (chair, Emirati), S08 (finance, MSA/English), S11 (remote via Teams)
Conditions: S11 remote through laptop speakers; light office noise

1. S03 opens, mentions the brief and the ICV requirement            [Emirati]
2. S08 states hosting cost: 340,000 dirhams per year, 3-year term   [MSA + English terms]
3. Discussion: cloud vs on-prem; S11 raises TDRA data residency     [code-switched]
4. DECISION: shortlist two cloud vendors
5. ACTION (owner + deadline): S08 sends cost comparison by 20 Nov
6. ACTION (no owner, no deadline): "someone should check the SLA"
7. S03 mentions a number that is then corrected (300 → 340 thousand)
```

Speakers may improvise around each line; natural hesitations and switching are
the point. Item 7, a corrected figure, is a deliberate trap for the summary.

---

## 3. Recording checklist

- [ ] Use the real setup: Teams call, organizer laptop mic, remote voices from speakers.
- [ ] 16 kHz or higher, mono or stereo WAV (the scripts resample).
- [ ] 10 s of room silence at the start (noise-floor calibration).
- [ ] Note the actual conditions per meeting (noise, distance, overlap) in the manifest's `notes`.
- [ ] File: `data/eval/meetings/m07/audio.wav`, documents in `m07/docs/`.

---

## 4. Annotation

### Folder layout

```
data/eval/meetings/
  manifest.jsonl
  m07/
    audio.wav
    docs/hosting_brief.pdf
    reference.jsonl
    facts.json
```

`manifest.jsonl`, one line per meeting:

```json
{"meeting": "m07", "split": "test", "audio": "m07/audio.wav", "reference": "m07/reference.jsonl", "facts": "m07/facts.json", "speakers": ["S03", "S08", "S11"], "notes": "remote S11 via speakers; light noise"}
```

### Reference transcript: `reference.jsonl`

One line per utterance, verbatim in the language spoken. Keep Emirati as
Emirati and English words in Latin script. Do not normalise to MSA.

```json
{"start": 12.4, "end": 17.9, "speaker": "S08", "text": "التكلفة تقريبا three hundred forty thousand درهم في السنة"}
```

**Avoid anchoring bias.** Correcting a model's draft is faster than typing from
scratch, but the reference then leans toward that model's wording, which
inflates its score. Do not draft from the adapted model. Instead:

```bash
python scripts/eval_pipeline.py transcribe --split all   # works before references exist
cp data/eval/meetings/results/m07/transcript_original.jsonl data/eval/meetings/m07/reference.jsonl
# now correct reference.jsonl by listening to the audio
```

The original (unadapted) model is the *weaker* arm, so any leftover anchoring
works against the hypothesis, not for it. Listen to every segment. Fix
words, speakers and timestamps.

### Key facts: `facts.json`

Written from the audio, **not** from any model summary.

```json
{
  "key_facts": ["Hosting cost is 340,000 AED per year", "Contract term is 3 years", "TDRA data residency applies"],
  "decisions": ["Shortlist two cloud vendors"],
  "actions": [
    {"description": "Send cost comparison", "owner": "S08", "due": "20 Nov"},
    {"description": "Check the SLA", "owner": null, "due": null}
  ]
}
```

`null` means it was not stated in the meeting. The system should then say
"Not specified".

---

## 5. Run the comparison

```bash
# 1. ASR arms through the live streaming path (+ WER vs your references)
python scripts/eval_pipeline.py transcribe --split test
# 2. Same Qwen, same prompt, three transcripts (start the vLLM server first)
./scripts/serve_qwen_vllm.sh &
python scripts/eval_pipeline.py summarise --split test
# 3. Blinded review sheets
python scripts/eval_pipeline.py sheets --split test
```

Outputs land in `data/eval/meetings/results/`:
- `review_claims.csv`: every decision/action/topic from systems A/B/C. The reviewer marks
  `supported` (yes/partial/no, judged against the audio or reference transcript),
  `critical_error` (wrong number, name, owner or date), and whether Arabic and English mean the same.
- `review_recall.csv`: every reference fact/decision/action. The reviewer marks whether each
  system's summary contains it, and for actions, whether owner and deadline are right.
- `KEY_do_not_share_with_reviewers.json`: which letter is which system. **Do not share it.**

### Reviewers

- Two bilingual reviewers, each with their own copy of both CSVs (Excel opens them with Arabic intact).
- Give them this rubric in writing:
  - **supported**: yes = everything in the item was said; partial = the gist was said but a detail is wrong
    or missing; no = not said, or contradicts what was said.
  - **critical_error**: a wrong number, amount, date, name or owner, or a decision that was not made.
  - Topics are context only; score decisions and actions.
- They review independently. Afterwards, discuss disagreements and record the resolved labels in a third file if needed.

```bash
python scripts/eval_pipeline.py score \
  --reviews r1_claims.csv r2_claims.csv \
  --recall  r1_recall.csv r2_recall.csv
```

This reports, per system: supported-claim precision, unsupported and critical-error
counts, Arabic/English mismatches, fact/decision/action recall, owner/deadline accuracy,
Cohen's kappa between reviewers, and the automatic number/citation flags.

### What to report

- ASR WER per arm on these meetings, next to the Mixat result.
- Per arm: supported precision, critical errors, recall, owner/deadline accuracy.
- The **human** arm is the ceiling: errors there come from Qwen, not ASR.
  The gap human → adapted → original is the effect of transcript quality.
- Reviewer agreement (kappa). With 12–20 meetings, call it a pilot and give counts, not only percentages.
