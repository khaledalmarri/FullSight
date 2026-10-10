"""Explicit one-time model preparation, separate from meeting requests."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from huggingface_hub import snapshot_download  # noqa: E402

from full_sight.config import settings  # noqa: E402

if __name__ == "__main__":
    models = [settings.embedding_model,
              settings.llm_model if settings.llm_backend == "mlx" else settings.llm_model_hf,
              settings.asr_model_baseline if settings.asr_backend == "mlx" else settings.asr_model_baseline_hf]
    for model in models:
        print(f"Preparing {model}")
        snapshot_download(model, token=settings.hf_token)
