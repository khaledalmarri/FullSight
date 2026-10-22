"""Convert a fine-tuned Whisper checkpoint for the faster_whisper backend.

faster-whisper runs CTranslate2 weights, not the transformers checkpoint that
full_sight.finetune writes. The copy goes to <checkpoint>/ct2, which is where
`load_asr("adapted")` looks for it; the original stays untouched, so the same
folder still loads through transformers (or on the Mac) unchanged.
"""

from __future__ import annotations

from pathlib import Path

from .whisper_backend import CT2_SUBDIR

# faster-whisper reads the tokenizer and the mel-bin count (80 for Small, 128 for
# Large-v3/Turbo) from these; without them a Large-v3 conversion decodes garbage.
_COPY_FILES = ("tokenizer.json", "preprocessor_config.json")


def convert_to_ct2(checkpoint: str | Path, quantization: str = "float16", force: bool = False) -> Path:
    try:
        from ctranslate2.converters import TransformersConverter
    except ImportError as exc:
        raise RuntimeError("conversion needs ctranslate2: pip install -r requirements-nvidia.txt") from exc

    checkpoint = Path(checkpoint)
    out = checkpoint / CT2_SUBDIR
    copy = [f for f in _COPY_FILES if (checkpoint / f).exists()]
    missing = set(_COPY_FILES) - set(copy)
    if missing:
        raise FileNotFoundError(f"{checkpoint} lacks {sorted(missing)}; save the processor with the model")
    TransformersConverter(str(checkpoint), copy_files=copy).convert(
        str(out), quantization=quantization, force=force)
    return out
