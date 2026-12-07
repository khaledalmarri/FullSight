# Downstream effect of ASR on caption translation (Mixat test)

1584 clips, 14 episodes. Reference = the same translation pipeline run on the human transcript. 95% CIs: episode bootstrap, 10,000 iterations, seed 13.

| ASR condition | chrF vs reference [95% CI] | Emirati | Code-switched | Numbers kept | English terms kept |
|---|---|---|---|---|---|
| whisper-large-v3-turbo-float16 | 65.6 [63.8, 67.4] | 68.9 | 62.5 | 88.0% of 25 | 61.4% of 2418 |
| whisper-large-v3-turbo-mixat-decoder-joined-float16 | 69.5 [68.5, 70.5] | 70.1 | 68.8 | 96.0% of 25 | 77.2% of 2418 |
| cohere-arabic-ar-float16 | 70.2 [68.9, 71.8] | 72.5 | 68.0 | 84.0% of 25 | 70.2% of 2418 |
| cohere-transcribe-arabic-mixat-decoder-float16 | 72.9 [71.9, 74.2] | 74.4 | 71.6 | 80.0% of 25 | 78.3% of 2418 |
| original-float16 | 51.7 [48.5, 54.7] | 56.5 | 47.3 | 72.0% of 25 | 44.7% of 2418 |
| adapted-float16 | 62.9 [61.5, 64.4] | 63.8 | 62.1 | 64.0% of 25 | 73.6% of 2418 |
| whisper-large-v3-turbo-mixat-decoder-joined-clean-float16 | 69.5 [68.3, 70.8] | 70.2 | 68.7 | 92.0% of 25 | 77.8% of 2418 |

## Paired difference vs whisper-large-v3-turbo-float16

| Condition | ΔchrF [95% CI] | Clips better / worse |
|---|---|---|
| whisper-large-v3-turbo-mixat-decoder-joined-float16 | +3.9 [+2.7, +4.9] | 961 / 585 |
| cohere-arabic-ar-float16 | +4.6 [+3.8, +5.4] | 964 / 532 |
| cohere-transcribe-arabic-mixat-decoder-float16 | +7.4 [+6.4, +8.4] | 1078 / 462 |
| original-float16 | -13.8 [-15.6, -12.2] | 311 / 1253 |
| adapted-float16 | -2.7 [-3.5, -2.0] | 695 / 873 |
| whisper-large-v3-turbo-mixat-decoder-joined-clean-float16 | +3.9 [+3.1, +4.6] | 957 / 588 |
