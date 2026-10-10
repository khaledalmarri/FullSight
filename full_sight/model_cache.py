"""Inference never downloads weights while processing meeting content."""
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=8)
def local_model_path(model_id: str) -> str:
    if Path(model_id).is_dir():
        return str(Path(model_id).resolve())
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(model_id, local_files_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Model {model_id} is not cached. Run scripts/download_models.py before the meeting; "
            "meeting requests do not download models or contact the web."
        ) from exc
