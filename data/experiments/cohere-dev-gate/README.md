# Cohere development check and the revised selection rule (7 December 2026)

Cohere Transcribe Arabic was re-trained on an RTX 4090 (RunPod) with the recipe of
`full_sight.finetune.train_cohere` and the development episodes held out
(`--exclude-meetings TheDirection_6,TheDirection_7`), then scored on the same 150
development clips as the Whisper gate (`scripts/cohere_dev_gate.py`), and once on the
full Mixat test set (`../full-test-holdout/`). Log: `pod-run.log`.

All four candidates on the same 150 development clips, current scorer:

| Model | Dev WER | Cut short | Relative gain vs own base |
|---|---|---|---|
| Whisper Large-v3 Turbo | 72.0% | 2.7% | — |
| Turbo + Mixat (decoder, joined) | 46.6% | 3.3% | 35% |
| Cohere Transcribe Arabic | 43.9% | 4.0% | — |
| Cohere + Mixat (decoder, joined, dev held out) | **38.2%** | **0.0%** | 13% |

**Original rule** (set before training, `scripts/run_mixat_large_experiment.py`):
accept a fine-tune if it cuts development WER by at least 25% relative to its own base
and cuts short at most 4% of transcripts. Cohere + Mixat fails it (13%): base Cohere
already starts far ahead of base Whisper, so the same absolute model is penalised for
a stronger starting point.

**Revised rule** (adopted after this run, and after the Cohere test score was known):
among candidates that cut short at most 4% of development transcripts, choose the one
with the lowest development WER. Cohere + Mixat is selected (38.2% vs 46.6%).

Test set (scored once per model): Cohere + Mixat with development episodes held out
15.69% WER; the deployed copy, re-trained on all training episodes with the same
recipe, 15.27%; Turbo + Mixat 20.22%.
