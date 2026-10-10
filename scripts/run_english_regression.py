"""Score stock and Mixat-adapted Whisper models on the English test sets.

Run after scripts/prepare_english_eval.py and the Mixat experiments. The adapted
Large-v3 is the stage chosen in data/experiments/mixat-whisper-large-v3/status.json.
A drop against the stock model of the same size is the forgetting this checks for.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETS = ["ami", "edacc", "librispeech"]
OUT = ROOT / "data/experiments/english-regression"


def main():
    status = json.loads((ROOT / "data/experiments/mixat-whisper-large-v3/status.json").read_text())
    models = {
        "small": "openai/whisper-small",
        "small-mixat": str(ROOT / "models/whisper-small-mixat"),
        "large-v3": "openai/whisper-large-v3",
        f"large-v3-mixat-{status['chosen']['stage']}": status["chosen"]["model"],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    summary: dict[str, dict] = {}
    for label, model in models.items():
        for name in SETS:
            out = OUT / f"{name}-{label}.json"
            if not out.exists():
                with (OUT / f"{name}-{label}.log").open("w") as log:
                    code = subprocess.run(
                        [sys.executable, "-u", "scripts/benchmark_mixat.py",
                         "--manifest", f"data/english/{name}/manifest.jsonl", "--model", model,
                         "--limit", "1000", "--output", str(out)],
                        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
                if code:
                    raise SystemExit(f"{label} on {name} failed; see {log.name}")
            summary.setdefault(label, {"model": model})[name] = json.loads(out.read_text())["wer"]["wer"]
            print(label, name, summary[label][name], flush=True)
    summary["chosen_large_stage"] = status["chosen"]["stage"]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
