"""Does better ASR give better downstream output? Caption translation on the Mixat test set.

The proposal's research question asks whether adapting speech recognition to
Emirati speech makes the meeting outputs more reliable, not only the transcript.
Mixat has no human English translations (its `translation` field renders English
words into Arabic), so the reference here is the system's own output on the
human transcript:

  reference arm  translate(human transcript)        -> the ceiling
  ASR arms       translate(ASR hypothesis) per model -> compared with the ceiling

Everything else is held fixed: the same production translation prompt and model
(Full Sight's `translate_text` messages, the configured LLM), decoding at
temperature 0, one clip at a time exactly as live captions are translated. Any
difference between arms therefore comes from the transcript alone.

Metrics per clip, against the reference arm's English:
  chrF           character n-gram F-score (0-100)
  numbers kept   digits in the reference translation that survive
  terms kept     English words spoken in the clip (Latin script in the human
                 transcript) that appear in the translation

Clips are grouped by episode for the confidence intervals (paired bootstrap over
the 14 test episodes, as in the ASR benchmark). Outputs are cached per arm, so a
rerun only translates what is missing.

    python scripts/downstream_mixat.py --arms whisper-large-v3-turbo-float16 \
        whisper-large-v3-turbo-mixat-decoder-joined-clean-float16
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FULL_TEST = ROOT / "data/experiments/full-test"
OUT = ROOT / "data/experiments/downstream"
SEED = 13
LATIN = re.compile(r"[A-Za-z][A-Za-z'\-]+")
DIGITS = re.compile(r"\d+(?:[.,]\d+)?")


def chrf(hyp: str, ref: str, n: int = 6, beta: float = 2.0) -> float:
    """Character n-gram F-score (chrF, Popović 2015), spaces removed, 0-100."""
    h, r = re.sub(r"\s+", "", hyp), re.sub(r"\s+", "", ref)
    precs, recs = [], []
    for k in range(1, n + 1):
        hg = Counter(h[i:i + k] for i in range(len(h) - k + 1))
        rg = Counter(r[i:i + k] for i in range(len(r) - k + 1))
        if not hg or not rg:
            continue
        match = sum((hg & rg).values())
        precs.append(match / sum(hg.values()))
        recs.append(match / sum(rg.values()))
    if not precs:
        return 0.0
    p, rc = sum(precs) / len(precs), sum(recs) / len(recs)
    return 0.0 if p + rc == 0 else 100 * (1 + beta ** 2) * p * rc / (beta ** 2 * p + rc)


def translate(text: str) -> str:
    """Full Sight's caption translation into English, at temperature 0."""
    from full_sight.config import settings
    from full_sight.llm import tasks
    from full_sight.llm.backend import load_llm
    from full_sight.utils import detect_language

    text = text.strip()
    if not text:
        return ""
    if detect_language(text) == "en":
        return text  # the app passes English through untranslated
    messages = [
        {"role": "system", "content": tasks.TRANSLATE_SYSTEM},
        {"role": "user", "content": tasks.TRANSLATE_USER.format(
            target_name=tasks.LANGUAGE_NAMES["en"], text=text)},
    ]
    out = load_llm().chat(messages, max_tokens=min(settings.llm_max_tokens, max(96, len(text) + 96)),
                          temperature=0.0)
    return tasks._clean_translation(out)


def load_clips(arm: str) -> dict[str, dict]:
    rows = [json.loads(line) for line in (FULL_TEST / f"{arm}.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return {r["id"]: r for r in rows}


def run_arm(name: str, texts: dict[str, str]) -> dict[str, str]:
    path = OUT / f"{name}.jsonl"
    done: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line:
                r = json.loads(line)
                done[r["id"]] = r["en"]
    todo = [i for i in texts if i not in done]
    if todo:
        print(f"{name}: translating {len(todo)} clips", flush=True)
        started = time.monotonic()
        with path.open("a", encoding="utf-8") as f:
            for n, i in enumerate(todo, 1):
                done[i] = translate(texts[i])
                f.write(json.dumps({"id": i, "en": done[i]}, ensure_ascii=False) + "\n")
                f.flush()
                if n % 100 == 0:
                    rate = n / (time.monotonic() - started)
                    print(f"  {n}/{len(todo)}  ({rate:.1f} clips/s)", flush=True)
    return done


def kept(ref_items: list[str], text: str) -> tuple[int, int]:
    have = text.lower()
    return sum(1 for x in ref_items if x.lower() in have), len(ref_items)


def bootstrap(per_episode: dict[str, list[float]], iters: int = 10000) -> tuple[float, float]:
    eps = list(per_episode)
    rng = random.Random(SEED)
    means = []
    for _ in range(iters):
        sample = [v for e in (rng.choice(eps) for _ in eps) for v in per_episode[e]]
        means.append(sum(sample) / len(sample))
    means.sort()
    return means[int(0.025 * iters)], means[int(0.975 * iters)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", required=True, help="full-test condition names (JSONL stems)")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N clips only")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    clips = {a: load_clips(a) for a in args.arms}
    ids = sorted(set.intersection(*(set(c) for c in clips.values())))
    if args.limit:
        ids = ids[: args.limit]
    first = clips[args.arms[0]]
    episode = {i: first[i]["meeting"] for i in ids}
    variety = {i: first[i]["variety"] for i in ids}

    ref_en = run_arm("reference", {i: first[i]["reference"] for i in ids})
    hyp_en = {a: run_arm(a, {i: clips[a][i]["hypothesis"] for i in ids}) for a in args.arms}

    results = {"clips": len(ids), "episodes": len(set(episode.values())), "arms": {}}
    for a in args.arms:
        per_ep: dict[str, list[float]] = defaultdict(list)
        by_var: dict[str, list[float]] = defaultdict(list)
        nums = [0, 0]
        terms = [0, 0]
        for i in ids:
            score = chrf(hyp_en[a][i], ref_en[i])
            per_ep[episode[i]].append(score)
            by_var[variety[i]].append(score)
            k, t = kept(DIGITS.findall(ref_en[i]), hyp_en[a][i])
            nums[0] += k
            nums[1] += t
            k, t = kept(LATIN.findall(first[i]["reference"]), hyp_en[a][i])
            terms[0] += k
            terms[1] += t
        scores = [s for v in per_ep.values() for s in v]
        lo, hi = bootstrap(per_ep)
        results["arms"][a] = {
            "chrf": sum(scores) / len(scores), "chrf_ci95": [lo, hi],
            "chrf_by_variety": {v: sum(s) / len(s) for v, s in by_var.items()},
            "numbers_kept": nums[0] / nums[1] if nums[1] else 0.0, "numbers_total": nums[1],
            "english_terms_kept": terms[0] / terms[1] if terms[1] else 0.0, "english_terms_total": terms[1],
        }

    # Paired differences against the first arm (the unadapted baseline).
    base = args.arms[0]
    results["paired_vs_" + base] = {}
    for a in args.arms[1:]:
        per_ep = defaultdict(list)
        for i in ids:
            per_ep[episode[i]].append(chrf(hyp_en[a][i], ref_en[i]) - chrf(hyp_en[base][i], ref_en[i]))
        diffs = [d for v in per_ep.values() for d in v]
        lo, hi = bootstrap(per_ep)
        results["paired_vs_" + base][a] = {
            "delta_chrf": sum(diffs) / len(diffs), "ci95": [lo, hi],
            "clips_better": sum(1 for d in diffs if d > 0), "clips_worse": sum(1 for d in diffs if d < 0),
        }

    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Downstream effect of ASR on caption translation (Mixat test)", "",
             f"{results['clips']} clips, {results['episodes']} episodes. Reference = the same "
             "translation pipeline run on the human transcript. 95% CIs: episode bootstrap, "
             "10,000 iterations, seed 13.", "",
             "| ASR condition | chrF vs reference [95% CI] | Emirati | Code-switched | Numbers kept | English terms kept |",
             "|---|---|---|---|---|---|"]
    for a, r in results["arms"].items():
        v = r["chrf_by_variety"]
        lines.append(f"| {a} | {r['chrf']:.1f} [{r['chrf_ci95'][0]:.1f}, {r['chrf_ci95'][1]:.1f}] "
                     f"| {v.get('emirati', 0):.1f} | {v.get('code_switched', 0):.1f} "
                     f"| {r['numbers_kept']:.1%} of {r['numbers_total']} "
                     f"| {r['english_terms_kept']:.1%} of {r['english_terms_total']} |")
    lines += ["", f"## Paired difference vs {base}", "", "| Condition | ΔchrF [95% CI] | Clips better / worse |", "|---|---|---|"]
    for a, r in results["paired_vs_" + base].items():
        lines.append(f"| {a} | {r['delta_chrf']:+.1f} [{r['ci95'][0]:+.1f}, {r['ci95'][1]:+.1f}] "
                     f"| {r['clips_better']} / {r['clips_worse']} |")
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
