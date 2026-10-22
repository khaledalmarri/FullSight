"""Explicit one-time model preparation, separate from meeting requests.

Fetches the weights for the backends this machine resolves to (MLX on the Mac;
faster-whisper / transformers on an NVIDIA PC), so a meeting never downloads.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from huggingface_hub import snapshot_download  # noqa: E402

from full_sight.asr.whisper_backend import resolve_model_id  # noqa: E402
from full_sight.config import settings  # noqa: E402
from full_sight.device import resolve_asr_backend, resolve_llm_backend, resolve_tts_backend  # noqa: E402

CHATTERBOX_REPO = "ResembleAI/chatterbox"

if __name__ == "__main__":
    asr_backend = resolve_asr_backend(settings.asr_backend)
    llm_backend = resolve_llm_backend(settings.llm_backend)
    print(f"ASR backend: {asr_backend}, LLM backend: {llm_backend}")
    models = [settings.embedding_model, resolve_model_id("baseline", asr_backend)]
    if llm_backend != "vllm":
        models.append(settings.llm_model if llm_backend == "mlx" else settings.llm_model_hf)
    if resolve_tts_backend(settings.tts_backend) == "chatterbox":
        models.append(CHATTERBOX_REPO)
    for model in models:
        print(f"Preparing {model}")
        snapshot_download(model, token=settings.hf_token)
