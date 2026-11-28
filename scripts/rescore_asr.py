"""Recompute the error counts in saved ASR runs with the current normaliser.

benchmark_asr_full.py stores word and character alignment counts next to each
hypothesis. When normalise_for_scoring changes, those counts are stale; this
rewrites them from the stored reference and hypothesis, leaving the
transcripts and timings untouched, so no model is re-run. Then regenerate the
report with scripts/analyze_asr_benchmark.py.

    python scripts/rescore_asr.py data/experiments/full-test data/experiments/full-test-pc
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from full_sight.eval.metrics import _levenshtein, normalise_for_scoring, wer  # noqa: E402


def char_counts(reference: str, hypothesis: str) -> dict:
    # Same as benchmark_asr_full.char_counts, which imports torch at module level.
    ref = list(normalise_for_scoring(reference).replace(" ", ""))
    hyp = list(normalise_for_scoring(hypothesis).replace(" ", ""))
    e = _levenshtein(ref, hyp)
    return {"c_sub": e.substitutions, "c_del": e.deletions, "c_ins": e.insertions, "c_ref": e.reference_length}


def rescore(path: Path) -> tuple[int, int, int, int] | None:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or "w_sub" not in rows[0]:
        return None  # not a benchmark_asr_full run (e.g. streaming latency records)
    before = sum(r["w_sub"] + r["w_del"] + r["w_ins"] for r in rows)
    for r in rows:
        w = wer(r["reference"], r["hypothesis"])
        r.update({"w_sub": w.substitutions, "w_del": w.deletions, "w_ins": w.insertions,
                  "w_ref": w.reference_length, **char_counts(r["reference"], r["hypothesis"])})
    after = sum(r["w_sub"] + r["w_del"] + r["w_ins"] for r in rows)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return len(rows), before, after, sum(r["w_ref"] for r in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path)
    args = ap.parse_args()
    for d in args.dirs:
        for path in sorted(d.glob("*.jsonl")):
            scored = rescore(path)
            if scored is None:
                continue
            n, before, after, ref = scored
            print(f"{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}: {n} clips, "
                  f"word errors {before} -> {after} (WER {before / ref:.2%} -> {after / ref:.2%})")


if __name__ == "__main__":
    main()
