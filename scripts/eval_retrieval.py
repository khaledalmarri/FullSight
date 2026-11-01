"""Compare dense-only and hybrid (dense + BM25) retrieval on your own questions.

Inputs, in data/eval/retrieval/ by default:
  docs/            the documents the questions are about (.pdf/.docx/.pptx/.txt)
  questions.jsonl  one question per line:
      {"question": "What budget code covers ICV fees?", "source": "brief.pdf", "locator": "p. 4"}
      {"question": "ما الميزانية المعتمدة؟", "source": "brief.pdf", "locator": ["p. 4", "p. 5"]}
      {"question": "Who won the football match?", "source": null}      # not in the documents

`locator` uses the app's own citations: "p. 4" (PDF), "slide 7" (PowerPoint),
a heading or "table 2" (Word), "¶ 3" (text). Run with --list-locators to print
every unit so you can copy them exactly.

Reported per condition: hit@1, hit@k, MRR for answerable questions, and the
share of unanswerable questions for which nothing passes the threshold (the
retrieval half of the "not in the sources" decline).

It also sweeps FULL_SIGHT_RETRIEVAL_MIN_SCORE. multilingual-e5 scores unrelated
text around 0.70 cosine, so the 0.30 default never declines anything; the sweep
shows which threshold keeps the right passages while emptying unanswerable ones.

    python scripts/eval_retrieval.py
    python scripts/eval_retrieval.py --list-locators
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from full_sight.config import settings  # noqa: E402
from full_sight.ingest.extract import extract_document  # noqa: E402
from full_sight.retrieval.store import PassageStore  # noqa: E402

DEFAULT_DIR = ROOT / "data/eval/retrieval"


def load_questions(path: Path) -> list[dict]:
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        q = json.loads(line)
        if "question" not in q:
            raise ValueError(f"{path}:{n}: missing 'question'")
        loc = q.get("locator")
        q["locators"] = [] if loc is None else ([loc] if isinstance(loc, str) else list(loc))
        out.append(q)
    return out


def score(store: PassageStore, questions: list[dict], hybrid: bool, top_k: int) -> dict:
    hit1 = hitk = rr = 0.0
    answerable = unanswerable = declined = 0
    rows = []
    for q in questions:
        hits = store.search(q["question"], top_k=top_k, hybrid=hybrid)
        got = [(h.passage.source, h.passage.locator) for h in hits]
        if q.get("source") is None:
            unanswerable += 1
            declined += not hits
            rows.append({"question": q["question"], "retrieved": got, "declined": not hits})
            continue
        answerable += 1
        rank = next((i for i, (src, loc) in enumerate(got, 1)
                     if src == q["source"] and (not q["locators"] or loc in q["locators"])), None)
        hit1 += rank == 1
        hitk += rank is not None
        rr += 1 / rank if rank else 0.0
        rows.append({"question": q["question"], "rank": rank, "retrieved": got})
    return {
        "condition": "hybrid" if hybrid else "dense",
        "answerable": answerable,
        "hit@1": hit1 / answerable if answerable else None,
        f"hit@{top_k}": hitk / answerable if answerable else None,
        "mrr": rr / answerable if answerable else None,
        "unanswerable": unanswerable,
        "correctly_empty": declined / unanswerable if unanswerable else None,
        "rows": rows,
    }


def sweep(store: PassageStore, questions: list[dict], top_k: int) -> list[dict]:
    """Dense top-k at threshold 0, then each candidate threshold applied after."""
    ranked = []
    for q in questions:
        hits = store.search(q["question"], top_k=top_k, min_score=0.0, hybrid=False)
        ranked.append((q, [(h.passage.source, h.passage.locator, h.score) for h in hits]))
    out = []
    for t in [x / 100 for x in range(65, 93)]:
        kept = empty = n_ans = n_un = 0
        for q, hits in ranked:
            above = [h for h in hits if h[2] >= t]
            if q.get("source") is None:
                n_un += 1
                empty += not above
            else:
                n_ans += 1
                kept += any(src == q["source"] and (not q["locators"] or loc in q["locators"])
                            for src, loc, _ in above)
        out.append({"threshold": t,
                    "answerable_still_found": kept / n_ans if n_ans else None,
                    "unanswerable_empty": empty / n_un if n_un else None})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--top-k", type=int, default=settings.retrieval_top_k)
    ap.add_argument("--list-locators", action="store_true")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    docs = sorted(p for p in (args.dir / "docs").glob("*") if p.is_file())
    if not docs:
        sys.exit(f"no documents in {args.dir / 'docs'}")
    store = PassageStore()
    for path in docs:
        doc = extract_document(path)
        if doc.error:
            print(f"skipped {path.name}: {doc.error}")
            continue
        store.add(doc.units)
        if args.list_locators:
            for u in doc.units:
                print(f"{u.source}\t{u.locator}\t{u.text[:70]!r}")
    if args.list_locators:
        return

    questions = load_questions(args.dir / "questions.jsonl")
    results = [score(store, questions, hybrid=h, top_k=args.top_k) for h in (False, True)]
    for r in results:
        k = f"hit@{args.top_k}"
        fmt = lambda v: "n/a" if v is None else f"{v:.1%}"  # noqa: E731
        print(f"{r['condition']:>6}: hit@1 {fmt(r['hit@1'])}  {k} {fmt(r[k])}  "
              f"MRR {fmt(r['mrr'])}  (n={r['answerable']})  "
              f"unanswerable correctly empty {fmt(r['correctly_empty'])} (n={r['unanswerable']})")
    thresholds = sweep(store, questions, args.top_k)
    print("\nmin_score sweep (dense): threshold → answerable still found / unanswerable empty")
    for row in thresholds[::3]:
        a, u = row["answerable_still_found"], row["unanswerable_empty"]
        print(f"  {row['threshold']:.2f} → {'n/a' if a is None else f'{a:.0%}'} / "
              f"{'n/a' if u is None else f'{u:.0%}'}")
    out = args.output or args.dir / "results.json"
    out.write_text(json.dumps({"top_k": args.top_k, "min_score": settings.retrieval_min_score,
                               "keyword_coverage": settings.retrieval_keyword_coverage,
                               "results": results, "threshold_sweep": thresholds},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"per-question detail: {out}")


if __name__ == "__main__":
    main()
