"""Analyse the full-test ASR runs written by scripts/benchmark_asr_full.py.

Aggregation is labelled explicitly:
  corpus WER/CER       = total errors / total reference words (characters)
  mean utterance CER   = unweighted mean of per-clip CER (the 64-clip headline)

Paired comparisons use the same clips in both conditions. Two bootstrap 95% CIs
are reported for each difference: resampling clips, and resampling whole episodes
(the only known grouping; speaker IDs are unavailable, so clips within an episode
are not independent and the episode CI is the one to cite).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from full_sight.eval.metrics import normalise_for_scoring  # noqa: E402

TURBO = "whisper-large-v3-turbo-float16"
TURBO_CLEAN = "whisper-large-v3-turbo-mixat-decoder-joined-clean-float16"
# Accepted by the development-set gate (scripts/run_mixat_large_experiment.py --clean-dev);
# the headline adapted Turbo result. TURBO_CLEAN and TURBO_DECODER were not selected on dev.
TURBO_JOINED = "whisper-large-v3-turbo-mixat-decoder-joined-float16"
TURBO_DECODER = "whisper-large-v3-turbo-mixat-decoder-float16"
COHERE = "cohere-ar-float16"
COHERE_AR = "cohere-arabic-ar-float16"
COHERE_MIXAT = "cohere-transcribe-arabic-mixat-decoder-float16"
RUNS = ("original-float32", "adapted-float32", "original-float16", "adapted-float16", TURBO, TURBO_JOINED,
        TURBO_CLEAN, TURBO_DECODER, COHERE, COHERE_AR, COHERE_MIXAT)
COMPARISONS = (
    ("adapted-float32", "original-float32", "adaptation effect, float32 (as in 64-clip sample)"),
    ("adapted-float16", "original-float16", "adaptation effect, float16 (deployed precision)"),
    ("adapted-float16", "adapted-float32", "precision effect, adapted model"),
    ("original-float16", "original-float32", "precision effect, original model"),
    (TURBO_JOINED, TURBO, "adaptation effect, Large-v3 Turbo (dev-selected: decoder, joined clips)"),
    (TURBO_CLEAN, TURBO_JOINED, "post-hoc variant: joined clean clips vs dev-selected"),
    (TURBO_DECODER, TURBO_JOINED, "dev-rejected variant: decoder on single clips vs dev-selected"),
    (TURBO_CLEAN, TURBO, "adaptation effect, Large-v3 Turbo (decoder, joined clean clips)"),
    (TURBO_CLEAN, "adapted-float16", "adapted Turbo vs adapted Small"),
    (TURBO, "adapted-float16", "unadapted Turbo vs adapted Small"),
    (COHERE_AR, TURBO, "Cohere Transcribe Arabic vs unadapted Turbo"),
    (COHERE_AR, TURBO_JOINED, "Cohere Transcribe Arabic vs adapted Turbo (dev-selected)"),
    (COHERE_AR, COHERE, "Cohere Arabic model vs general Cohere model"),
    (COHERE, TURBO, "general Cohere vs unadapted Turbo"),
    (COHERE_MIXAT, COHERE_AR, "adaptation effect, Cohere Transcribe Arabic (decoder, joined clips; not dev-gated)"),
    (COHERE_MIXAT, TURBO_JOINED, "adapted Cohere vs adapted Turbo (dev-selected)"),
)
ARABIC = re.compile(r"[؀-ۿ]")
LATIN = re.compile(r"[a-z]")
NUMBER = re.compile(
    r"[0-9٠-٩]|\b(one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|percent)\b"
    r"|(واحد|اثنين|ثلاث|أربع|اربع|خمس|ست|سبع|ثمان|تسع|عشر|مية|مائة|ميه|ألف|الف|مليون|بالمية)")


def load(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def composition(reference: str) -> str:
    """Script mix of the reference tokens; a script label, not a dialect label."""
    toks = normalise_for_scoring(reference).split()
    ar = sum(bool(ARABIC.search(t)) for t in toks)
    en = sum(bool(LATIN.search(t)) for t in toks)
    total = max(ar + en, 1)
    if en / total >= 0.8:
        return "english_heavy"
    if ar / total >= 0.8:
        return "arabic_heavy"
    return "mixed"


def summary(recs: list[dict]) -> dict:
    a = lambda k: np.array([r[k] for r in recs], dtype=float)  # noqa: E731
    wref, cref = a("w_ref").sum(), a("c_ref").sum()
    werr = a("w_sub") + a("w_del") + a("w_ins")
    cerr = a("c_sub") + a("c_del") + a("c_ins")
    secs, audio = a("seconds"), a("audio_seconds")
    utt_cer = cerr / np.maximum(a("c_ref"), 1)
    return {
        "clips": len(recs),
        "reference_words": int(wref),
        "corpus_wer": float(werr.sum() / wref),
        "wer_substitutions": int(a("w_sub").sum()), "wer_deletions": int(a("w_del").sum()),
        "wer_insertions": int(a("w_ins").sum()),
        "corpus_cer": float(cerr.sum() / cref),
        "mean_utterance_cer": float(utt_cer.mean()),
        "runaway_clips": int(((a("w_ins") > a("w_ref")) & (a("w_ref") > 0)).sum()),
        "empty_hypotheses": sum(not r["hypothesis"].strip() for r in recs),
        "rtf": float(secs.sum() / audio.sum()),
        "median_clip_seconds": float(np.median(secs)),
        "p95_clip_seconds": float(np.percentile(secs, 95)),
        "audio_hours": float(audio.sum() / 3600),
    }


def token_recall(recs: list[dict], pattern: re.Pattern) -> float | None:
    """Bag-of-words recall of reference tokens in one script (order ignored)."""
    hit = total = 0
    for r in recs:
        hyp = normalise_for_scoring(r["hypothesis"]).split()
        pool = {}
        for t in hyp:
            pool[t] = pool.get(t, 0) + 1
        for t in normalise_for_scoring(r["reference"]).split():
            if pattern.search(t):
                total += 1
                if pool.get(t, 0) > 0:
                    pool[t] -= 1
                    hit += 1
    return hit / total if total else None


def paired_bootstrap(a: list[dict], b: list[dict], b_iter: int, seed: int) -> dict:
    """CI for corpus-rate difference a-b, resampling clips and resampling episodes."""
    rng = np.random.default_rng(seed)
    def arrs(recs, kind):
        p = "w" if kind == "wer" else "c"
        err = np.array([r[f"{p}_sub"] + r[f"{p}_del"] + r[f"{p}_ins"] for r in recs], float)
        return err, np.array([r[f"{p}_ref"] for r in recs], float)
    episodes = np.array([r["meeting"] for r in a])
    groups = [np.flatnonzero(episodes == e) for e in np.unique(episodes)]
    out = {}
    for kind in ("wer", "cer"):
        ea, ref = arrs(a, kind)
        eb, _ = arrs(b, kind)
        point = (ea.sum() - eb.sum()) / ref.sum()
        n = len(a)
        idx = rng.integers(0, n, size=(b_iter, n))
        clip = (ea[idx].sum(1) - eb[idx].sum(1)) / ref[idx].sum(1)
        ep = np.empty(b_iter)
        for i in range(b_iter):
            sel = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
            ep[i] = (ea[sel].sum() - eb[sel].sum()) / ref[sel].sum()
        out[kind] = {"difference": float(point),
                     "ci95_clip": [float(x) for x in np.percentile(clip, [2.5, 97.5])],
                     "ci95_episode": [float(x) for x in np.percentile(ep, [2.5, 97.5])],
                     "episodes": len(groups)}
    wa, wb = arrs(a, "wer")[0], arrs(b, "wer")[0]
    out["clips_fewer_errors"], out["clips_more_errors"] = int((wa < wb).sum()), int((wa > wb).sum())
    out["identical_hypotheses"] = sum(x["hypothesis"] == y["hypothesis"] for x, y in zip(a, b, strict=True))
    return out


def breakdown(recs: list[dict]) -> dict:
    buckets = {
        "dataset_label": lambda r: r["variety"],
        "script_composition": lambda r: composition(r["reference"]),
        "contains_number": lambda r: "yes" if NUMBER.search(normalise_for_scoring(r["reference"])) else "no",
    }
    out = {}
    for name, key in buckets.items():
        groups: dict[str, list] = {}
        for r in recs:
            groups.setdefault(key(r), []).append(r)
        out[name] = {k: {m: v for m, v in summary(g).items()
                         if m in ("clips", "reference_words", "corpus_wer", "corpus_cer", "mean_utterance_cer")}
                     for k, g in sorted(groups.items())}
    out["token_recall"] = {"arabic_tokens": token_recall(recs, ARABIC), "english_tokens": token_recall(recs, LATIN)}
    return out


def sample_consistency(full: dict[str, dict], sample_path: Path) -> dict | None:
    """Do the 64 sample clips reproduce the earlier float32 benchmark hypotheses?"""
    if not sample_path.exists():
        return None
    old = json.loads(sample_path.read_text(encoding="utf-8"))["records"]
    same = sum(full[r["id"]]["hypothesis"].strip() == r["hypothesis"].strip() for r in old if r["id"] in full)
    return {"sample_clips": len(old), "identical_hypotheses": same}


def pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def report(result: dict) -> str:
    lines = ["# Full Mixat test-set ASR benchmark", "",
             f"Generated by `scripts/analyze_asr_benchmark.py`. {result['note']}", "",
             "## Overall", "",
             "| Condition | Clips | Corpus WER | S / D / I | Corpus CER | Mean utt. CER | Runaway | RTF | Median / p95 s | Peak GPU GB |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in result["runs"].items():
        o, m = s["overall"], s.get("meta") or {}
        peak = m.get("peak_mps_driver_bytes_last_session") or m.get("peak_cuda_allocated_bytes_last_session")
        peak = f"{peak / 1e9:.2f}" if peak else "—"
        lines.append(f"| {name} | {o['clips']} | {pct(o['corpus_wer'])} | {o['wer_substitutions']} / {o['wer_deletions']} / "
                     f"{o['wer_insertions']} | {pct(o['corpus_cer'])} | {pct(o['mean_utterance_cer'])} | {o['runaway_clips']} | "
                     f"{o['rtf']:.3f} | {o['median_clip_seconds']:.2f} / {o['p95_clip_seconds']:.2f} | {peak} |")
    lines += ["", "## Paired comparisons (A − B; negative = A has fewer errors)", "",
              "| A vs B | Purpose | ΔWER [episode 95% CI] | ΔWER clip CI | ΔCER [episode 95% CI] | Clips A better / worse |",
              "|---|---|---|---|---|---|"]
    for c in result["comparisons"]:
        w, ch = c["wer"], c["cer"]
        lines.append(f"| {c['a']} vs {c['b']} | {c['purpose']} | {pct(w['difference'])} [{pct(w['ci95_episode'][0])}, "
                     f"{pct(w['ci95_episode'][1])}] | [{pct(w['ci95_clip'][0])}, {pct(w['ci95_clip'][1])}] | "
                     f"{pct(ch['difference'])} [{pct(ch['ci95_episode'][0])}, {pct(ch['ci95_episode'][1])}] | "
                     f"{c['clips_fewer_errors']} / {c['clips_more_errors']} |")
    lines += ["", "## Breakdowns (corpus WER / corpus CER)", ""]
    names = list(result["runs"])
    for bucket in ("dataset_label", "script_composition", "contains_number"):
        keys = sorted({k for s in result["runs"].values() for k in s["breakdown"][bucket]})
        lines += [f"### {bucket}", "", "| Group | Clips | " + " | ".join(names) + " |",
                  "|---|---|" + "---|" * len(names)]
        for k in keys:
            first = next(s["breakdown"][bucket][k] for s in result["runs"].values() if k in s["breakdown"][bucket])
            cells = []
            for n in names:
                g = result["runs"][n]["breakdown"][bucket].get(k)
                cells.append(f"{pct(g['corpus_wer'])} / {pct(g['corpus_cer'])}" if g else "—")
            lines.append(f"| {k} | {first['clips']} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["### Bag-of-words token recall", "", "| Condition | Arabic tokens | English tokens |", "|---|---|---|"]
    for n, s in result["runs"].items():
        t = s["breakdown"]["token_recall"]
        lines.append(f"| {n} | {pct(t['arabic_tokens'])} | {pct(t['english_tokens'])} |")
    lines += ["", "## Reproduction check against the 64-clip float32 sample", ""]
    for n, s in result["runs"].items():
        if s.get("sample_consistency"):
            sc = s["sample_consistency"]
            lines.append(f"- {n}: {sc['identical_hypotheses']}/{sc['sample_clips']} identical hypotheses")
    lines += ["", "## Limitations", ""] + [f"- {x}" for x in result["limitations"]]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=ROOT / "data/experiments/full-test")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--runs", default=",".join(RUNS), help="comma-separated run names in --dir")
    ap.add_argument("--compare", action="append", default=[], metavar="A,B",
                    help="extra paired comparison of run A against run B (repeatable)")
    args = ap.parse_args()
    runs = args.runs.split(",")
    data = {n: load(args.dir / f"{n}.jsonl") for n in runs if (args.dir / f"{n}.jsonl").exists()}
    comparisons = COMPARISONS + tuple((*c.split(","), "requested comparison") for c in args.compare)
    if not data:
        raise SystemExit(f"no runs in {args.dir}")
    ids = sorted(set.intersection(*(set(d) for d in data.values())))
    if any(len(d) != len(ids) for d in data.values()):
        print("warning: runs cover different clips; analysing the shared subset only", file=sys.stderr)
    sample = {"original-float32": ROOT / "data/experiments/mixat-whisper-small/baseline.json",
              "adapted-float32": ROOT / "data/experiments/mixat-whisper-small/adapted.json"}
    result = {"note": f"{len(ids)} shared official test clips; bootstrap {args.bootstrap} iterations, seed {args.seed}.",
              "runs": {}, "comparisons": [],
              "limitations": [
                  "Mixat test audio is podcast speech, not meeting audio; meeting evaluation remains separate (planner §15 step 3).",
                  "Speaker IDs are unavailable; the episode bootstrap accounts for within-episode correlation only.",
                  "dataset_label comes from the release's language field (Arabic → 'emirati'); it is not a dialect annotation. "
                  "No MSA-specific or pure-English test clips exist, so no claims are made for those varieties.",
                  "contains_number uses digits and a small number-word list; names and technical terms need manual annotation.",
                  "Timing is single-stream on an otherwise idle machine; it is not live caption latency or concurrent capacity. "
                  "Exception: the decoder and decoder-joined Turbo runs (5 Dec) shared the GPU with another job, so their "
                  "RTF and latency are inflated; accuracy is unaffected. Same architecture as the other Turbo runs.",
                  "Peak GPU memory: on MPS, the driver allocation sampled after each clip in the final session, not an exact "
                  "peak; on CUDA, the allocator's own peak.",
              ]}
    for n, d in data.items():
        recs = [d[i] for i in ids]
        meta_path = args.dir / f"{n}.meta.json"
        result["runs"][n] = {"overall": summary(recs), "breakdown": breakdown(recs),
                             "meta": json.loads(meta_path.read_text()) if meta_path.exists() else None,
                             "sample_consistency": sample_consistency(d, sample[n]) if n in sample else None}
    for a, b, purpose in comparisons:
        if a in data and b in data:
            result["comparisons"].append({"a": a, "b": b, "purpose": purpose, **paired_bootstrap(
                [data[a][i] for i in ids], [data[b][i] for i in ids], args.bootstrap, args.seed)})
    (args.dir / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.dir / "RESULTS.md").write_text(report(result), encoding="utf-8")
    print(report(result))


if __name__ == "__main__":
    main()
