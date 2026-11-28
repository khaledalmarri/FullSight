# Active local models

Activated on 2026-10-01:

- ASR: `models/whisper-small-mixat`, the one-epoch Mixat fine-tune, through
  Transformers on MPS. `.env` selects `adapted` for new meetings. The existing
  prepared meeting without a transcript was also updated; historical transcript
  provenance is retained. The database was backed up before this change.
- LLM: `mlx-community/Qwen3-4B-Instruct-2507-4bit`, served by official vLLM Metal
  0.30.0 / vLLM 0.30.0+cpu using Metal GPU kernels. The vLLM package's `+cpu` wheel
  label does not describe the selected Metal execution backend.

The [official vLLM Metal installation guide](https://docs.vllm.ai/projects/vllm-metal/en/stable/installation/)
provides native Apple Silicon wheels. They are installed in `.venv-vllm`, isolated
from the application's `.venv`. The existing cached Qwen revision is
`50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`.

## Starting after a restart

From the project root, in separate terminals:

```sh
bash scripts/serve_qwen_vllm.sh
.venv/bin/python -m full_sight --port 8010
```

The Qwen launcher uses cached weights only and binds to `127.0.0.1:8020`, with
OpenAI-compatible endpoints under `/v1` and served model ID `fullsight-qwen`.
It disables usage telemetry, limits context to 16,384 tokens, allows two sequences,
and sets a 20% GPU memory budget. It does not install a system login service.
Application HTTP calls bypass proxy environment settings and reject non-loopback
URLs. A stopped service produces an explicit error rather than switching models.

`.env` keeps the selected ASR and LLM settings across application restarts.
`FULL_SIGHT_SEQUENTIAL_MODELS=false` permits the small trained Whisper model and
the separately served quantized Qwen model to coexist. Unloading the application's
LLM wrapper does not unload the external vLLM server; stop that process to release
its allocation.

## Verification

The trained ASR was exercised through `load_asr().transcribe`, including the
actual MPS inference path. Token-only generation avoids a Transformers 5.17
encoder-decoder cache-return bug on MPS. vLLM's `/v1/models` and bilingual chat
completion returned HTTP 200. The integrated bilingual-summary smoke result is
recorded in `data/experiments/mixat-whisper-small/activation.json`.

The earlier 64-clip benchmark used float32 evaluation. Production inference uses
float16 on MPS. On the full 1,584-clip test set (2026-10-02), float16 and float32
gave the same corpus WER (27.62% vs 27.63%, episode CI of the difference within ±0.04 pp); see
`data/experiments/full-test/RESULTS.md`. Live caption latency has not been benchmarked.
The API and generation smoke checks do not establish multi-user capacity.

### Observed summary limitation

The integration smoke test generated both languages and parsed the expected
summary structure, but the English decision changed 14 million to 4 million.
Greedy decoding repeated that error; a second example changed 26.5 to 6.5.
`qwen-deterministic-smoke.json` retains these observations. This is a numerical
fidelity failure, not an endpoint failure. Activation does not imply summaries
are verified: the existing organizer review/approval requirement remains essential.
