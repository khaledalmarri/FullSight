"""Upload a fine-tuned Mixat checkpoint to the Hugging Face Hub.

Needs a write-scoped login (`python -c "from huggingface_hub import login; login()"`).
Uploads the final weights, config, tokenizer and training records, not the
intermediate checkpoint-* folders.

    python report/upload_model.py turbo     # Whisper Large-v3 Turbo (gate-selected)
    python report/upload_model.py cohere    # Cohere Transcribe Arabic (Full Sight default)
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "turbo": ("models/whisper-large-v3-turbo-mixat-decoder-joined",
              "KhaledAlMarri/whisper-large-v3-turbo-mixat-emirati", "MODEL_CARD.md",
              "Upload Mixat-adapted Whisper Large-v3 Turbo (decoder, joined clips)"),
    "cohere": ("models/cohere-transcribe-arabic-mixat-decoder",
               "KhaledAlMarri/cohere-transcribe-arabic-mixat-emirati", "MODEL_CARD_COHERE.md",
               "Upload Mixat-adapted Cohere Transcribe Arabic (decoder, joined clips)"),
}

which = sys.argv[1] if len(sys.argv) > 1 else "turbo"
model_dir, repo_id, card_name, message = MODELS[which]
api = HfApi()
api.create_repo(repo_id, repo_type="model", private=False, exist_ok=True)
card = (Path(__file__).parent / card_name).read_text().replace("<REPO_ID>", repo_id)
api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo_id,
                commit_message="Add model card")
api.upload_folder(folder_path=ROOT / model_dir, repo_id=repo_id,
                  ignore_patterns=["checkpoint-*", "checkpoint-*/**"], commit_message=message)
print(f"https://huggingface.co/{repo_id}")
