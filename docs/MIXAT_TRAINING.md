# Mixat ASR experiment

The official [Mixat project](https://github.com/mbzuai-nlp/mixat) links its updated
transcriptions through [PolyWER](https://github.com/mbzuai-nlp/PolyWER) to
[`sqrk/mixat-tri`](https://huggingface.co/datasets/sqrk/mixat-tri). The preparation
script pins revision `ea2f4bbb3f2cc52bfbc7dfcc50cf1a27394f2eed`. The release is
CC BY-NC-SA 4.0; retain attribution and the noncommercial/share-alike conditions.

## Data and split policy

`python scripts/prepare_mixat.py` downloads the release and creates
`data/mixat/manifest.jsonl` and `provenance.json`. Original train (The Direction)
and test (Think With Hessa) partitions are retained. Podcast/episode identifiers
come from filenames; speaker IDs are unavailable and remain null. This is a
source-separated experiment, not an independently verified speaker-disjoint
meeting benchmark.

Targets use `transcript`, never `translation` or `transliteration`. Only square
bracket annotation delimiters and repeated whitespace are removed. Arabic
dialect and English words are preserved. Audio is mixed to mono and resampled to
16 kHz PCM. Empty targets, clips under 0.2 seconds or over 30 seconds, and duplicate
PCM are excluded and recorded. A cross-split PCM duplicate aborts preparation.
Audio is never truncated against a complete transcript. Alignment and transcript
quality still need bilingual human review.

There is no independently speaker-disjoint development set in this release.
The first experiment therefore uses one predeclared epoch, without checkpoint
selection or hyperparameter tuning on test audio. Do not add a random utterance
validation split and claim speaker independence.

## Run and observe

With the environment active and Whisper Small downloaded:

```sh
python scripts/run_mixat_experiment.py
```

The runner first evaluates unadapted `openai/whisper-small`, then trains one epoch
(full weights, float32, batch 8, accumulation 1, learning rate 1e-5, warmup 25,
seed 13), then evaluates the final checkpoint. Both evaluations use the same 64
evenly spaced official test utterances, greedy decoding with automatic language
detection and transcription task. This is a sample benchmark, not a score on the
entire Mixat test set. Arabic/English training labels contain the appropriate
Whisper prefix while preserving the original mixed-language text.

Progress and artifacts:

- `data/experiments/mixat-whisper-small/status.json`: running, failed or completed stage.
- `data/experiments/mixat-whisper-small/{baseline,training,adapted_evaluation}.log`.
- `data/experiments/mixat-whisper-small/{baseline,adapted,comparison}.json`.
- `data/experiments/mixat-whisper-small/run_plan.json`: fixed commands and provenance.
- `models/whisper-small-mixat/`: final checkpoint, processor, training configuration,
  metrics and trainer state. Checkpoints are saved every 100 optimizer updates;
  the most recent two are retained. `training_info.json` records step-boundary
  MPS memory samples (not an exact peak GPU allocation measurement).

The live app's baseline configuration is not changed by this experiment. Review
held-out results before choosing an adapted model for the app. A separate
consented meeting evaluation is still required by `planner.md`.

Resume an interrupted training stage with the original training arguments and
`--resume-from-checkpoint models/whisper-small-mixat/checkpoint-N`. Run the adapted
evaluation afterward; the experiment runner refuses to overwrite an existing
model directory. The small feasibility checkpoint in
`models/whisper-small-mixat-probe` is only a two-update compatibility test.
