# Evaluation

Implements proposal §4. Everything here is automatic unless marked **human**.

## The manifest

One JSONL record per utterance, in `data/eval/manifest.jsonl`:

```json
{"id": "mtg01_u003",
 "meeting": "mtg01",
 "audio": "audio/mtg01.wav",
 "start": 12.4, "end": 17.9,
 "speaker": "S3",
 "variety": "emirati",
 "reference": "احنا نحتاج data engineers للمشروع الجديد",
 "translation_ar": "نحن نحتاج إلى مهندسي بيانات للمشروع الجديد",
 "translation_en": "We need data engineers for the new project",
 "split": "test"}
```

`id`, `audio` and `reference` are required; the rest is optional. `audio` may be
relative to the manifest. Omit `start`/`end` for a whole file.

`variety` is one of `emirati`, `msa`, `english`, `code_switched`. **Annotate it.**
Emirati and MSA share a script, so no automatic rule can separate them — with the
field absent, both fall into `msa` and the comparison the project exists to make
becomes invisible.

## Split integrity

Train and test must be disjoint by meeting **and** by speaker (§2). A speaker in
both sides means the adapted model is being scored on voices it trained on.

`check_split_disjoint()` verifies it and `run_eval` reports the result alongside
the numbers. It warns rather than aborts: on a small consented corpus a leak may
be unavoidable, and then it has to be *reported*, not silently tolerated.

`finetune/data.py::build_splits` splits by group (meeting, else speaker), assigning
whole groups to one side. It refuses to run with fewer than two groups rather than
fake a held-out set.

## Metrics

### Speech recognition

**WER**, per variety and overall, with a substitution / deletion / insertion
breakdown. An adapted model that trades deletions for substitutions is doing
something different from one that simply improves, and a single rate hides that.

Aggregated at corpus level — total errors over total reference words — not as a
mean of per-utterance rates, so a three-word utterance does not weigh as much as a
thirty-word one.

**CER**, reported beside WER. Arabic attaches clitics to the word, so one wrong
affix costs a whole word in WER; CER is the fairer headline.

Hypothesis and reference are normalised identically before alignment: lowercased,
depunctuated, and for Arabic folded over alef/ya/ta-marbuta variants, diacritics
and tatweel. Without that, WER largely measures whether the model wrote أ or ا.

**Real-time factor**, mean and max. A live-captioning claim needs it.

### Captions

**Latency** — utterance completion to stable caption — from `first_audio_at` on
each committed segment, reported as median, p90 and max. Only meaningful under
real-time replay (`--realtime`, or live capture); at full speed the number is an
artefact. Translation delay is included, since it is part of what a participant
waits for.

### Speakers

**Assignment error**, with `wrong` and `unassigned` counted separately. Predicted
labels are arbitrary, so each is first mapped to the reference label it most often
co-occurs with. Reference labels come from the manifest's `speaker` field.

### Documents

**Extraction accuracy** as CER plus a coverage ratio. CER alone hides truncation —
an extractor that drops half a page still scores well on what it kept.

### Grounding

**Citation support**, automatically: how many answers claimed as available cite
resolvable evidence, how often the system declines, and precision/recall against
gold citations when the question file supplies them.

Questions marked `"unavailable": true` test whether it declines when it should:

```json
[{"question": "What is the approved budget?", "citations": ["brief.docx (§ 2)"]},
 {"question": "How many engineers were approved?", "unavailable": true}]
```

**Human** — answer correctness, translation meaning, summary factual errors,
decision correctness and action ownership. Bilingual annotators; the automatic
half only checks that claims are *supported*, never that they are *right*.

## Running it

```bash
python -m full_sight.eval.run_eval \
    --manifest data/eval/manifest.jsonl \
    --split test \
    --conditions baseline adapted \
    --translate \
    --qa data/eval/questions.json \
    --summarise \
    --out data/eval/results.json
```

Conditions run sequentially, each releasing its weights before the next loads.

Downstream stages are opt-in because they cost LLM time. Each runs on the
transcript *that condition produced* — translation scored on recognised text, not
on the reference; QA answered from the degraded transcript. That propagation is
the point: it is how "better recognition → better records" gets tested rather than
assumed.

## Reporting

`results.json` carries the config block (models, window and commit seconds,
retrieval thresholds) with the numbers, so a result is reproducible from the file
plus a commit. Per-utterance rows are kept for error analysis.

The comparison to report is per-variety WER against the downstream measures across
conditions. The claim the proposal wants tested is conditional — if adapted WER
improves on Emirati and code-switched speech while citation support and summary
accuracy do not, that is a finding, not a failure.
