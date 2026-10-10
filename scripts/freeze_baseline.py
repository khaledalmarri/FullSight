"""Freeze the current experimental baseline into one dated, hashed manifest.

Planner §15 step 1. Records what a later run must match to be comparable:
checkpoint and data hashes, model/data revisions, prompts, decoding settings,
dependency versions, hardware, precision and the results available so far.
Nothing is downloaded and nothing is modified outside the output directory.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
EXP = ROOT / "data/experiments/mixat-whisper-small"
# The vLLM venv has no pip, so list installed distributions directly.
PACKAGES = ("import importlib.metadata as m; "
            "print('\\n'.join(sorted(f\"{d.metadata['Name']}=={d.version}\" for d in m.distributions())))")


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def hash_dir(path: Path, patterns=("*.json", "*.safetensors", "*.txt", "*.model")) -> dict[str, str]:
    """Hash the files that define a checkpoint; skip optimizer/intermediate checkpoints."""
    files = sorted({p for pat in patterns for p in path.glob(pat) if p.is_file()})
    return {p.name: sha256(p) for p in files}


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"unavailable: {exc}"


def cached_snapshot(repo: str) -> Path | None:
    """The cached snapshot that refs/main points to, even when non-PyTorch files are absent."""
    from huggingface_hub.constants import HF_HUB_CACHE
    cache = Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}"
    ref = cache / "refs/main"
    return cache / "snapshots" / ref.read_text().strip() if ref.exists() else None


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path,
                    default=ROOT / f"data/experiments/baseline-{dt.date.today().isoformat()}/freeze.json")
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; a freeze is never overwritten")

    from full_sight.config import settings
    from full_sight.llm import prompts

    whisper = cached_snapshot("openai/whisper-small")
    qwen = cached_snapshot("mlx-community/Qwen3-4B-Instruct-2507-4bit")
    adapted = ROOT / "models/whisper-small-mixat"
    manifest = ROOT / "data/mixat/manifest.jsonl"
    prompt_text = {k: v for k, v in vars(prompts).items() if k.isupper() and isinstance(v, str)}

    freeze = {
        "frozen_at": dt.datetime.now(dt.UTC).isoformat(),
        "purpose": "Reference point for planner §15; later runs must match or report differences.",
        "asr": {
            "original": {"repo": "openai/whisper-small",
                         "revision": whisper.name if whisper else None,
                         "files": hash_dir(whisper) if whisper else None},
            "adapted": {"path": str(adapted.relative_to(ROOT)), "files": hash_dir(adapted),
                        "training_info": read_json(adapted / "training_info.json"),
                        "train_results": read_json(adapted / "train_results.json")},
            "decoding": {"strategy": "greedy", "num_beams": 1, "do_sample": False, "max_length": 448,
                         "task": "transcribe", "language": settings.asr_language or "auto-detect"},
            "precision": {"sample_benchmark": "float32 on MPS",
                          "production": "float16 on MPS, float32 on CPU (full_sight/asr/whisper_backend.py)"},
            "scoring": "full_sight.eval.metrics.normalise_for_scoring: lowercase, punctuation removed, "
                       "Arabic orthography folded (normalise_arabic), whitespace collapsed",
        },
        "llm": {"repo": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
                "revision": qwen.name if qwen else None,
                "server": (ROOT / "scripts/serve_qwen_vllm.sh").read_text(),
                "prompts_sha256": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in prompt_text.items()},
                "prompts_module_sha256": sha256(ROOT / "full_sight/llm/prompts.py")},
        "data": {"manifest": str(manifest.relative_to(ROOT)), "manifest_sha256": sha256(manifest),
                 "provenance": read_json(ROOT / "data/mixat/provenance.json")},
        "code": {p: sha256(ROOT / p) for p in (
            "scripts/benchmark_mixat.py", "scripts/benchmark_asr_full.py", "scripts/analyze_asr_benchmark.py",
            "docs/EVALUATION_PROTOCOL.md",
            "full_sight/eval/metrics.py", "full_sight/asr/whisper_backend.py",
            "full_sight/finetune/train_whisper.py") if (ROOT / p).exists()},
        "results_so_far": {"sample_64": read_json(EXP / "comparison.json"),
                           "activation": read_json(EXP / "activation.json"),
                           "qwen_numeric_failures": read_json(EXP / "qwen-deterministic-smoke.json")},
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "cpu": run(["sysctl", "-n", "machdep.cpu.brand_string"]),
            "memory_bytes": run(["sysctl", "-n", "hw.memsize"]),
            "app_packages": run([str(ROOT / ".venv/bin/python"), "-c", PACKAGES]).splitlines(),
            "vllm_packages": run([str(ROOT / ".venv-vllm/bin/python"), "-c", PACKAGES]).splitlines(),
        },
        "reproduce": {
            "sample_64": "see data/experiments/mixat-whisper-small/run_plan.json",
            "full_test": "python scripts/benchmark_asr_full.py --model <original|adapted> --dtype <float32|float16>; "
                         "python scripts/analyze_asr_benchmark.py",
            "llm_server": "bash scripts/serve_qwen_vllm.sh",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(freeze, ensure_ascii=False, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
