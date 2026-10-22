"""Fine-tune Whisper for Emirati/English code-switched speech.

    python -m full_sight.finetune.train_whisper --manifest data/eval/manifest.jsonl
    python scripts/prepare_mixat.py
    python -m full_sight.finetune.train_whisper --manifest data/mixat/manifest.jsonl --no-validation

Produces the "adapted" arm of the experiment. The checkpoint is written with its
processor so it loads straight through `load_asr("adapted")`; point
FULL_SIGHT_ASR_MODEL_ADAPTED at it and the whole pipeline switches arms.

Two choices worth stating:

* Generation detects language. Training labels include Whisper's language/task
  prefix and preserve the original Arabic/English transcript verbatim.
* Full fine-tuning by default, LoRA behind --lora. Whisper Small is 244M
  parameters and fits comfortably in 36 GB, so the usual reason for LoRA does not
  apply; it stays available for the low-data case, where adapting every weight on
  a few hours of speech overfits. Whisper Large (1.55B) does not fit a full fp32
  AdamW fine-tune in 36 GB: use --lora, or --freeze-encoder to train the decoder
  only. A LoRA adapter is merged into the saved weights, so the output loads like
  any other checkpoint.

Runs on an NVIDIA GPU (bf16 mixed precision), Apple MPS (fp32), or CPU. On a
12 GB card, Large-v3 Turbo trains with --freeze-encoder (the best Mixat recipe so
far) at the default batch; a full Turbo fine-tune needs --optim adamw_bnb_8bit
and a smaller --batch-size with more --grad-accum. The checkpoint is saved in
float32 and loads unchanged on the Mac.

Bilingual meetings: Mixat is 3% English, so adapting on it alone can cost plain
English. --extra-manifest adds the train split of other corpora (e.g. English
meeting speech) to training only; held-out scoring stays on the main source.

    python -m full_sight.finetune.train_whisper --manifest data/mixat/manifest.jsonl \\
        --no-validation --base-model openai/whisper-large-v3-turbo --freeze-encoder \\
        --join-seconds 28 --min-words-per-second 1 \\
        --extra-manifest data/english-train/manifest.jsonl \\
        --output models/whisper-large-v3-turbo-emirati --convert-ct2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import settings
from ..device import peak_rss_bytes, torch_device
from ..utils import dtype_kwarg
from .data import (
    MIXAT_DEFAULT,
    Example,
    build_splits,
    drop_partial_transcripts,
    from_hf,
    from_manifest,
    join_adjacent,
)

log = logging.getLogger(__name__)


@dataclass
class Collator:
    """Pad features and labels, and strip the prompt token the model re-adds."""

    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: list[dict]) -> dict:

        audio_batch = self.processor.feature_extractor.pad(
            [{"input_features": f["input_features"]} for f in features],
            return_tensors="pt",
        )
        label_batch = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features], return_tensors="pt"
        )
        # -100 marks padding as ignored by the loss.
        labels = label_batch["input_ids"].masked_fill(
            label_batch.attention_mask.ne(1), -100
        )
        # generate() prepends the decoder start token itself; keeping it in the
        # labels would train the model to emit it twice.
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch = {"input_features": audio_batch["input_features"], "labels": labels}
        if "attention_mask" in audio_batch:
            batch["attention_mask"] = audio_batch["attention_mask"]
        return batch


def _prepare(examples: list[Example], processor) -> list[dict]:  # noqa: ANN001
    """Turn raw audio into log-mel features and label ids."""
    out = []
    for ex in examples:
        if len(ex.audio) > settings.sample_rate * 30:
            raise ValueError("training audio exceeds 30 seconds; segment with aligned text first")
        feats = processor.feature_extractor(
            ex.audio, sampling_rate=settings.sample_rate
        ).input_features[0]
        language = "arabic" if any("\u0600" <= ch <= "\u06ff" for ch in ex.text) else "english"
        processor.tokenizer.set_prefix_tokens(language=language, task="transcribe")
        labels = processor.tokenizer(ex.text).input_ids
        if len(labels) > 448:
            raise ValueError("training target exceeds Whisper's 448-token context")
        out.append({"input_features": feats, "labels": labels})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", help="local JSONL manifest of recordings")
    src.add_argument("--hf-dataset", nargs="?", const=MIXAT_DEFAULT,
                     help="Hugging Face dataset id (default: Mixat)")

    ap.add_argument("--base-model", default=settings.asr_model_baseline_hf)
    ap.add_argument("--output", default="models/whisper-small-emirati")
    ap.add_argument("--hf-split", default="train")
    ap.add_argument("--text-column", default=None)
    ap.add_argument("--limit", type=int, default=None)

    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-steps", type=int, default=-1,
                    help="bounded feasibility run; overrides epochs")
    ap.add_argument("--no-validation", action="store_true",
                    help="manifest only: fixed-budget training without checkpoint selection")
    ap.add_argument("--resume-from-checkpoint", default=None)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-fraction", type=float, default=0.1)
    ap.add_argument("--group-by", default="meeting", choices=["meeting", "speaker"],
                    help="unit the held-out split is taken over (manifest only)")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--lora", action="store_true",
                    help="parameter-efficient adaptation (needs peft)")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=None, help="default: 2 * r")
    ap.add_argument("--lora-targets", default="q_proj,v_proj",
                    help="comma-separated module names to adapt")
    ap.add_argument("--freeze-encoder", action="store_true",
                    help="train the decoder only (full weights, encoder frozen)")
    ap.add_argument("--join-seconds", type=float, default=0,
                    help="join back-to-back training clips up to this length (0: off); "
                         "applied after the held-out split")
    ap.add_argument("--min-words-per-second", type=float, default=0,
                    help="drop train/eval clips whose transcript is this sparse (0: keep all); "
                         "applied after the held-out split, before joining")
    ap.add_argument("--eval-before", action="store_true",
                    help="score the unadapted model on the held-out split first")
    ap.add_argument("--extra-manifest", action="append", default=[],
                    help="add this manifest's train split to training only (repeatable); "
                         "e.g. English speech so adaptation does not cost English")
    ap.add_argument("--optim", default="adamw_torch",
                    help="Trainer optimizer; adamw_bnb_8bit (needs bitsandbytes) cuts "
                         "optimizer memory ~4x for full fine-tunes on a 12 GB GPU")
    ap.add_argument("--convert-ct2", action="store_true",
                    help="also write a CTranslate2 copy to <output>/ct2 for the "
                         "faster_whisper backend (needs ctranslate2)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import torch
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        TrainerCallback,
        WhisperForConditionalGeneration,
        WhisperProcessor,
        set_seed,
    )

    set_seed(args.seed)
    # ---------------- data ----------------
    if args.manifest:
        from ..eval.dataset import check_split_disjoint, load_manifest
        manifest = load_manifest(args.manifest)
        audit = check_split_disjoint(manifest)
        if not audit["disjoint"]:
            raise SystemExit(f"refusing split leakage: {audit['leaks']}")
        examples = from_manifest(args.manifest, split="train", group_by=args.group_by)
        if not examples:
            raise SystemExit("no train split: refusing to train on dev/test recordings")
        if args.limit:
            examples = examples[:args.limit]
        validation = from_manifest(args.manifest, split="dev", group_by=args.group_by)
        if args.no_validation:
            if validation:
                raise SystemExit("manifest has dev data; omit --no-validation to use it")
            train_examples, eval_examples = examples, []
        elif validation:
            train_examples, eval_examples = examples, validation
        else:
            train_examples, eval_examples = build_splits(
                examples, eval_fraction=args.eval_fraction, seed=args.seed,
            )
    else:
        if args.no_validation:
            raise SystemExit("--no-validation requires a reviewed manifest with official splits")
        if args.hf_split != "train":
            raise SystemExit("use the official train split; do not train on test/dev data")
        examples = from_hf(args.hf_dataset, split=args.hf_split,
                           text_column=args.text_column, limit=args.limit)
        train_examples, eval_examples = build_splits(
            examples, eval_fraction=args.eval_fraction, seed=args.seed,
        )

    if args.min_words_per_second:
        train_examples = drop_partial_transcripts(train_examples, args.min_words_per_second)
        eval_examples = drop_partial_transcripts(eval_examples, args.min_words_per_second)
    if args.join_seconds:
        train_examples = join_adjacent(train_examples, args.join_seconds)

    extra_counts = {}
    for extra in args.extra_manifest:
        # Train split only: an extra corpus never contributes held-out data, so
        # the reported scores stay on the main source.
        extra_examples = from_manifest(extra, split="train", group_by=args.group_by)
        if not extra_examples:
            raise SystemExit(f"{extra} has no train split")
        extra_counts[extra] = len(extra_examples)
        train_examples = train_examples + extra_examples
        log.info("added %d training clips from %s", len(extra_examples), extra)

    # ---------------- model ----------------
    log.info("base model: %s", args.base_model)
    processor = WhisperProcessor.from_pretrained(args.base_model)
    # fp32 explicitly: v5 otherwise loads the checkpoint's own dtype, which is
    # fp16 for Large-v3 and does not train on MPS (see the note below).
    model = WhisperForConditionalGeneration.from_pretrained(
        args.base_model, **dtype_kwarg(torch.float32))

    # Detect language during generation and transcribe rather than translate.
    model.generation_config.language = None
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    if hasattr(model.config, "forced_decoder_ids"):
        model.config.forced_decoder_ids = None

    if args.freeze_encoder:
        model.freeze_encoder()
    lora_targets = [t.strip() for t in args.lora_targets.split(",") if t.strip()]
    if args.lora:
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise SystemExit("--lora needs peft: pip install peft") from exc
        model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha or 2 * args.lora_r,
            lora_dropout=0.05, bias="none", target_modules=lora_targets,
        ))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    log.info("trainable parameters: %d / %d (%.2f%%)",
             trainable, total_params, 100 * trainable / total_params)

    log.info("featurising %d train / %d eval", len(train_examples), len(eval_examples))
    train_ds = _prepare(train_examples, processor)
    eval_ds = _prepare(eval_examples, processor) if eval_examples else None
    processor.tokenizer.set_prefix_tokens(language=None, task="transcribe")

    # ---------------- metric ----------------
    from ..eval.metrics import wer as word_error_rate

    def compute_metrics(pred) -> dict:  # noqa: ANN001
        label_ids = np.where(pred.label_ids == -100,
                             processor.tokenizer.pad_token_id, pred.label_ids)
        hyps = processor.batch_decode(pred.predictions, skip_special_tokens=True)
        refs = processor.batch_decode(label_ids, skip_special_tokens=True)
        total = word_error_rate("", "")
        for r, h in zip(refs, hyps, strict=True):
            total = total + word_error_rate(r, h)
        return {"wer": round(total.rate, 4)}

    # ---------------- training ----------------
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch_device()
    use_mps = device == "mps"
    # CUDA: bf16 autocast (Ampere and newer, e.g. an RTX 40-series), fp16 with
    # loss scaling on older cards. MPS has no bf16/fp16 autocast path for this
    # model that trains stably; fp32 there is slower but correct.
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device == "cuda" and not use_bf16
    if device == "cuda":
        log.info("GPU: %s, %.1f GB", torch.cuda.get_device_name(0),
                 torch.cuda.get_device_properties(0).total_memory / 1e9)

    class MemoryMonitor(TrainerCallback):
        peak_mps_allocated = 0
        peak_mps_driver = 0

        def on_step_end(self, args, state, control, **kwargs):
            if use_mps:
                self.peak_mps_allocated = max(self.peak_mps_allocated, torch.mps.current_allocated_memory())
                self.peak_mps_driver = max(self.peak_mps_driver, torch.mps.driver_allocated_memory())

    memory = MemoryMonitor()

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=max(1, args.batch_size // 2),
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        gradient_checkpointing=True,
        # Non-reentrant: with a frozen base, the reentrant variant would see no
        # input requiring grad and silently drop the LoRA gradients.
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=use_fp16,
        bf16=use_bf16,
        use_cpu=device == "cpu",
        optim=args.optim,
        predict_with_generate=True,
        generation_max_length=200,
        logging_steps=5,
        logging_first_step=True,
        save_strategy="epoch" if eval_ds else "steps",
        save_steps=args.save_steps,
        eval_strategy="epoch" if eval_ds else "no",
        load_best_model_at_end=bool(eval_ds),
        metric_for_best_model="wer",
        greater_is_better=False,
        save_total_limit=2,
        report_to=[],
        seed=args.seed,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=Collator(processor, model.config.decoder_start_token_id),
        compute_metrics=compute_metrics if eval_ds else None,
        processing_class=processor,
        callbacks=[memory],
    )

    before = None
    if args.eval_before and eval_ds:
        before = trainer.evaluate(metric_key_prefix="before")
        log.info("unadapted held-out metrics: %s", before)

    log.info("training on %s (%s)", device, "bf16" if use_bf16 else "fp16" if use_fp16 else "fp32")
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()

    if args.lora:
        # Merge so the checkpoint loads through load_asr() like a full model;
        # the adapter alone is kept beside it for the record.
        trainer.model.save_pretrained(str(out_dir / "adapter"))
        trainer.model.merge_and_unload().save_pretrained(str(out_dir))
    else:
        trainer.save_model(str(out_dir))
    processor.save_pretrained(str(out_dir))

    # Record what produced this checkpoint: the report needs it, and so does
    # anyone rerunning the comparison.
    (out_dir / "training_info.json").write_text(
        json.dumps({
            "base_model": args.base_model,
            "base_model_revision": getattr(model.config, "_commit_hash", None),
            "source": args.manifest or (args.hf_dataset or "mixat-default"),
            "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest() if args.manifest else None,
            "extra_train_manifests": {
                m: {"clips": n, "sha256": hashlib.sha256(Path(m).read_bytes()).hexdigest()}
                for m, n in extra_counts.items()
            },
            "device": device,
            "precision": "bf16" if use_bf16 else "fp16" if use_fp16 else "fp32",
            "optim": args.optim,
            "train_utterances": len(train_examples),
            "eval_utterances": len(eval_examples),
            "held_out_groups": sorted({e.group for e in eval_examples if e.group}),
            "epochs": args.epochs,
            "completed_steps": trainer.state.global_step,
            "max_steps": args.max_steps,
            "validation": "dev" if eval_ds else "none; fixed training budget, no checkpoint selection",
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lora": args.lora,
            "lora_r": args.lora_r if args.lora else None,
            "lora_targets": lora_targets if args.lora else None,
            "freeze_encoder": args.freeze_encoder,
            "join_seconds": args.join_seconds,
            "min_words_per_second": args.min_words_per_second,
            "trainable_parameters": trainable,
            "total_parameters": total_params,
            "eval_before": before,
            "eval_history": [h for h in trainer.state.log_history if "eval_wer" in h],
            "group_by": args.group_by,
            "seed": args.seed,
            "metrics": result.metrics,
            "process_peak_rss_bytes": peak_rss_bytes(),
            "sampled_peak_mps_allocated_bytes": memory.peak_mps_allocated,
            "sampled_peak_mps_driver_bytes": memory.peak_mps_driver,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if args.convert_ct2:
        from ..asr.convert import convert_to_ct2
        try:
            print(f"CTranslate2 copy: {convert_to_ct2(out_dir)}")
        except Exception as exc:  # the checkpoint is saved; conversion can be redone
            log.error("CTranslate2 conversion failed (%s); rerun scripts/convert_ct2.py", exc)

    print(f"\nsaved adapted model to {out_dir}")
    print("Use it with (FULL_SIGHT_* variables, or the same keys in .env):")
    print(f"  FULL_SIGHT_ASR_MODEL_ADAPTED={out_dir}")
    print("  python -m full_sight.eval.run_eval --conditions baseline adapted")


if __name__ == "__main__":
    main()
