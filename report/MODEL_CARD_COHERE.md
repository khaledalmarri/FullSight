---
license: cc-by-nc-sa-4.0
language:
  - ar
  - en
base_model: CohereLabs/cohere-transcribe-arabic-07-2026
datasets:
  - sqrk/mixat-tri
pipeline_tag: automatic-speech-recognition
tags:
  - cohere-transcribe
  - emirati-arabic
  - code-switching
model-index:
  - name: cohere-transcribe-arabic-mixat-emirati
    results:
      - task:
          type: automatic-speech-recognition
        dataset:
          name: Mixat (official test split, 1,584 clips)
          type: sqrk/mixat-tri
          split: test
        metrics:
          - type: wer
            value: 15.27
          - type: cer
            value: 5.49
---

# Cohere Transcribe Arabic fine-tuned on Mixat (Emirati Arabic–English)

Cohere Transcribe Arabic adapted to Emirati Arabic with English code-switching. It is
the default speech model of the Full Sight multilingual meeting assistant
([code](https://github.com/khaledalmarri/FullSight)).

## Results (full Mixat test set, 1,584 clips, 5.86 h, float16)

| System | WER | CER | WER Emirati | WER code-switched | English words kept in Latin script |
|---|---|---|---|---|---|
| CohereLabs/cohere-transcribe-arabic-07-2026 | 21.63% | 10.26% | 17.78% | 24.94% | 42.1% |
| Whisper Large-v3 Turbo fine-tuned the same way | 20.22% | 7.04% | 17.62% | 22.47% | 73.5% |
| **this model** | **15.27%** | **5.49%** | **12.85%** | **17.34%** | **68.7%** |

Paired WER change, episode-bootstrap 95% CI: −6.36 points [−7.13, −5.49] against the
base model, −4.96 [−7.08, −3.83] against the fine-tuned Whisper Turbo. Scored on an
RTX 4070 (CUDA) and an Apple M4 Max (MPS) with identical results. Scoring lower-cases,
strips punctuation and folds Arabic orthographic variants in both hypothesis and reference.

**Selection.** A copy trained with the development episodes (`TheDirection_6`,
`TheDirection_7`) held out scores 38.2% development WER against 46.6% for the
fine-tuned Whisper Turbo and 43.9% for the base model, with no transcripts cut short,
and 15.69% WER on the test set. It fails the original Whisper acceptance rule (at least
25% relative gain over its own base; it gains 13%), so the rule was revised, after this
run and after the test score was known, to pick the lowest development WER among
candidates that cut short at most 4% of transcripts. This model is the same recipe
retrained on all training episodes. Details: `data/experiments/cohere-dev-gate/` in the
code repository.

## Training

- Data: Mixat train split (podcast *The Direction*) via `sqrk/mixat-tri`, revision
  `ea2f4bb`. The test split is a different podcast (*Think With Hessa*), with no shared
  episodes, audio or transcripts.
- Clips under 0.8 words/s dropped (426 of 3,722); consecutive utterances from the same
  episode joined into clips of up to 20 s (2,160 training examples).
- Encoder frozen; decoder trained (170 M of 2,066 M parameters). 2 epochs, learning
  rate 1e-5, batch size 8, warm-up 50 steps, seed 13. About 3 minutes on an RTX 4070 SUPER.
- Rebuild: `python -m full_sight.finetune.train_cohere --manifest data/mixat/audio/manifest.jsonl`.

## Usage

The model has no language detection; decode with the Arabic prompt, which also writes
English spans in Latin script. It gives no word timings.

```python
from transformers import AutoProcessor, CohereAsrForConditionalGeneration
processor = AutoProcessor.from_pretrained("<REPO_ID>")
model = CohereAsrForConditionalGeneration.from_pretrained("<REPO_ID>")
```

In Full Sight, set `FULL_SIGHT_ASR_MODEL_ADAPTED` to the downloaded folder; the cohere
backend is selected automatically.

## Limitations

Mixat is podcast speech, not meetings, and publishes no speaker IDs. The model has not
been evaluated on MSA-only or English-only speech. Licensed CC BY-NC-SA 4.0 to follow the
Mixat training data; the base model is Apache 2.0.
