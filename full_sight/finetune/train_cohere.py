"""Fine-tune Cohere Transcribe Arabic for Emirati/English code-switched speech.

    python scripts/localize_mixat.py --splits test,train
    python -m full_sight.finetune.train_cohere --manifest data/mixat/audio/manifest.jsonl \\
        --output models/cohere-transcribe-arabic-mixat-decoder
    python scripts/benchmark_asr_full.py --manifest data/mixat/audio/manifest.jsonl \\
        --model models/cohere-transcribe-arabic-mixat-decoder --dtype float16 \\
        --output-dir data/experiments/full-test-pc

The recipe is the best Whisper one (decoder-joined-clean): the encoder is frozen
and only the decoder trains, for a fixed budget of 2 epochs at 1e-5 on the
official train split, with back-to-back clips joined up to 20 s and clips under
0.8 words/s dropped. There is no validation and no checkpoint selection; the
test split is scored once, afterwards.

The model is a 1.9B-parameter Conformer encoder with a 154M-parameter decoder.
The frozen encoder runs in bf16 without gradients; the decoder trains in fp32
under bf16 autocast, which fits a 12 GB GPU. The checkpoint is saved in bf16, the
base model's own precision.

Targets are the decoder prompt for Arabic with punctuation (what generation uses)
followed by the verbatim transcript and end-of-text; the loss covers only the
transcript and end-of-text. English spans stay in Latin script, as Mixat writes
them, which the base model often transliterates instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import settings
from ..device import peak_rss_bytes, torch_device
from ..utils import dtype_kwarg
from .data import Example, drop_partial_transcripts, from_manifest, join_adjacent

log = logging.getLogger(__name__)

BASE_MODEL = "CohereLabs/cohere-transcribe-arabic-07-2026"


@dataclass
class Collator:
    """Featurise a batch of raw audio and build prompt-prefixed decoder targets."""

    processor: Any
    prompt_ids: list[int]
    eos_id: int
    pad_id: int

    def __call__(self, features: list[dict]) -> dict:
        import torch

        audio = self.processor.feature_extractor(
            [f["audio"] for f in features], sampling_rate=settings.sample_rate,
            return_tensors="pt", return_attention_mask=True,
        )
        seqs = [self.prompt_ids + f["text_ids"] + [self.eos_id] for f in features]
        width = max(len(s) for s in seqs) - 1
        decoder_input_ids = torch.full((len(seqs), width), self.pad_id, dtype=torch.long)
        decoder_attention_mask = torch.zeros((len(seqs), width), dtype=torch.long)
        labels = torch.full((len(seqs), width), -100, dtype=torch.long)
        for i, s in enumerate(seqs):
            n = len(s) - 1
            decoder_input_ids[i, :n] = torch.tensor(s[:-1])
            decoder_attention_mask[i, :n] = 1
            # Position t predicts token t+1; the prompt's own continuation is not learned.
            target = torch.tensor(s[1:])
            target[: len(self.prompt_ids) - 1] = -100
            labels[i, :n] = target
        return {"input_features": audio["input_features"], "attention_mask": audio["attention_mask"],
                "decoder_input_ids": decoder_input_ids, "decoder_attention_mask": decoder_attention_mask,
                "labels": labels}


def _prepare(examples: list[Example], tokenizer, max_tokens: int) -> list[dict]:  # noqa: ANN001
    out = []
    for ex in examples:
        if len(ex.audio) > settings.sample_rate * 30:
            raise ValueError("training audio exceeds 30 s, where the feature extractor starts chunking")
        ids = tokenizer(ex.text, add_special_tokens=False).input_ids
        if len(ids) > max_tokens:
            raise ValueError(f"training target exceeds {max_tokens} tokens")
        out.append({"audio": ex.audio, "text_ids": ids})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="local JSONL manifest with an official train split")
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--output", default="models/cohere-transcribe-arabic-mixat-decoder")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="bounded feasibility run; overrides epochs")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--join-seconds", type=float, default=20)
    ap.add_argument("--min-words-per-second", type=float, default=0.8)
    ap.add_argument("--exclude-meetings", default="",
                    help="comma-separated training episodes to hold out, e.g. the development "
                         "gate's TheDirection_6,TheDirection_7")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--resume-from-checkpoint", default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import torch
    from transformers import (
        AutoProcessor,
        CohereAsrForConditionalGeneration,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    from ..eval.dataset import check_split_disjoint, load_manifest

    set_seed(args.seed)
    audit = check_split_disjoint(load_manifest(args.manifest))
    if not audit["disjoint"]:
        raise SystemExit(f"refusing split leakage: {audit['leaks']}")
    examples = from_manifest(args.manifest, split="train")
    if not examples:
        raise SystemExit("no train split: refusing to train on dev/test recordings")
    held_out = {m for m in args.exclude_meetings.split(",") if m}
    if held_out:
        before = len(examples)
        examples = [ex for ex in examples if ex.group not in held_out]
        log.info("held out %d clips from %s", before - len(examples), sorted(held_out))
        if before == len(examples):
            raise SystemExit(f"--exclude-meetings matched no training clips: {sorted(held_out)}")
    if args.limit:
        examples = examples[: args.limit]
    if args.min_words_per_second:
        examples = drop_partial_transcripts(examples, args.min_words_per_second)
    if args.join_seconds:
        examples = join_adjacent(examples, args.join_seconds)

    device = torch_device()
    if device != "cuda" or not torch.cuda.is_bf16_supported():
        raise SystemExit("train_cohere needs an NVIDIA GPU with bf16 (RTX 30-series or newer)")
    log.info("GPU: %s, %.1f GB", torch.cuda.get_device_name(0),
             torch.cuda.get_device_properties(0).total_memory / 1e9)

    processor = AutoProcessor.from_pretrained(args.base_model)
    model = CohereAsrForConditionalGeneration.from_pretrained(args.base_model, **dtype_kwarg(torch.float32))
    # model.model.freeze_encoder() calls a method ParakeetEncoder lacks (transformers 5.20).
    model.model.encoder.requires_grad_(False)
    model.model.encoder.to(torch.bfloat16)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    log.info("trainable parameters: %d / %d (%.2f%%)", trainable, total_params, 100 * trainable / total_params)

    prompt_ids = processor.get_decoder_prompt_ids(language="ar", punctuation=True)
    max_tokens = model.config.max_position_embeddings - len(prompt_ids) - 1
    train_ds = _prepare(examples, processor.tokenizer, max_tokens)
    log.info("training examples: %d", len(train_ds))

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        logging_steps=5,
        logging_first_step=True,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to=[],
        seed=args.seed,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=Collator(processor, prompt_ids, processor.tokenizer.eos_token_id,
                               processor.tokenizer.pad_token_id),
    )
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()

    model.to(torch.bfloat16).save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    (out_dir / "training_info.json").write_text(json.dumps({
        "base_model": args.base_model,
        "base_model_revision": getattr(model.config, "_commit_hash", None),
        "source": args.manifest,
        "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        "recipe": "frozen encoder (bf16), decoder trained (fp32, bf16 autocast); Arabic+punctuation prompt",
        "train_utterances": len(train_ds),
        "validation": "none; fixed training budget, no checkpoint selection",
        "held_out_meetings": sorted(held_out),
        "epochs": args.epochs,
        "completed_steps": trainer.state.global_step,
        "max_steps": args.max_steps,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "warmup": args.warmup,
        "join_seconds": args.join_seconds,
        "min_words_per_second": args.min_words_per_second,
        "trainable_parameters": trainable,
        "total_parameters": total_params,
        "seed": args.seed,
        "metrics": result.metrics,
        "process_peak_rss_bytes": peak_rss_bytes(),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "torch": torch.__version__,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved adapted model to {out_dir}")


if __name__ == "__main__":
    main()
