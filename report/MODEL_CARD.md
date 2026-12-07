---
license: cc-by-nc-sa-4.0
language:
  - ar
  - en
base_model: openai/whisper-large-v3-turbo
datasets:
  - sqrk/mixat-tri
pipeline_tag: automatic-speech-recognition
tags:
  - whisper
  - emirati-arabic
  - code-switching
model-index:
  - name: whisper-large-v3-turbo-mixat-emirati
    results:
      - task:
          type: automatic-speech-recognition
        dataset:
          name: Mixat (official test split, 1,584 clips)
          type: sqrk/mixat-tri
          split: test
        metrics:
          - type: wer
            value: 20.22
          - type: cer
            value: 7.04
---

# Whisper Large-v3 Turbo fine-tuned on Mixat (Emirati Arabic–English)

Whisper Large-v3 Turbo adapted to Emirati Arabic with English code-switching,
trained for the Full Sight multilingual meeting assistant
([code](https://github.com/khaledalmarri/FullSight)).

## Results (full Mixat test set, 1,584 clips, 5.86 h, float16)

| System | WER | CER | WER Emirati | WER code-switched | English words kept in Latin script |
|---|---|---|---|---|---|
| openai/whisper-large-v3-turbo | 27.94% | 14.82% | 21.52% | 33.46% | 24.6% |
| **this model** | **20.22%** | **7.04%** | **17.62%** | **22.47%** | **73.5%** |

Paired WER change against the base model: −7.72 points, episode-bootstrap 95% CI
[−10.12, −4.75]. Scoring lower-cases, strips punctuation and folds Arabic
orthographic variants in both hypothesis and reference.

## Training

- Data: Mixat train split (podcast *The Direction*) via `sqrk/mixat-tri`, revision
  `ea2f4bb`; episodes `TheDirection_6` and `TheDirection_7` held out for model selection.
  The test split is a different podcast (*Think With Hessa*), with no shared episodes,
  audio or transcripts.
- Consecutive utterances from the same episode joined into clips of up to 20 s
  (3,256 utterances → 2,094 clips).
- Encoder frozen; decoder trained (172 M of 809 M parameters). 2 epochs, learning
  rate 1e-5, batch size 8, seed 13.
- Selected by a predeclared development gate: at least 25% relative WER reduction
  and at most 4% truncated transcripts (dev WER 75.4% → 52.1%, 3.3% truncated).

## Usage

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="<REPO_ID>")
print(asr("clip.wav", generate_kwargs={"task": "transcribe"})["text"])
```

Leave the language unset so Whisper can handle code-switched speech; English words
are written in Latin script, as in the Mixat transcripts.

## Limitations

Evaluated on podcast speech, not meeting audio. Mixat releases no speaker IDs, so
speaker disjointness beyond the podcast boundary is not verified. There are no MSA-only
or English-only clips in the test set.

## License

The training data (Mixat) is CC BY-NC-SA 4.0, so this model is released under the same
non-commercial, share-alike terms. Please cite Mixat: M. Al Ali and H. Aldarmaki,
"Mixat: A Data Set of Bilingual Emirati-English Speech," SIGUL 2024.
