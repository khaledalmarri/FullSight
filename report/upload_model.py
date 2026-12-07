"""Upload the selected Mixat checkpoint to the Hugging Face Hub.

Needs a write-scoped login (`python -c "from huggingface_hub import login; login()"`).
Uploads the final weights, config, tokenizer and training records, not the
intermediate checkpoint-* folders.
"""
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models/whisper-large-v3-turbo-mixat-decoder-joined"
REPO_ID = "KhaledAlMarri/whisper-large-v3-turbo-mixat-emirati"

api = HfApi()
api.create_repo(REPO_ID, repo_type="model", private=False, exist_ok=True)
card = (Path(__file__).parent / "MODEL_CARD.md").read_text().replace("<REPO_ID>", REPO_ID)
api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=REPO_ID,
                commit_message="Add model card")
api.upload_folder(folder_path=MODEL_DIR, repo_id=REPO_ID, ignore_patterns=["checkpoint-*", "checkpoint-*/**"],
                  commit_message="Upload Mixat-adapted Whisper Large-v3 Turbo (decoder, joined clips)")
print(f"https://huggingface.co/{REPO_ID}")
