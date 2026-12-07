"""Compare local LLMs on Full Sight's own tasks, with Full Sight's own prompts.

Each model runs the production functions in full_sight/llm/tasks.py (question
answering with declines, bilingual summary, Emirati translation, agenda), so
what differs between rows is the model and nothing else: same prompts, same
retrieval, same temperature, same MLX runtime.

Scored automatically from data/eval/llm_compare/evalset.json (development data):

  QA          correct = expected number/keyword in the answer AND not declined;
              decline = unanswerable question answered "not available";
              cited = answer cites one of the topic's documents.
  Summary     decision recall, action recall, owner errors (a named owner where
              none was stated, or the wrong person), deadline recall, numbers not
              found in the transcript (llm.verify), Arabic/English mismatches,
              the corrected-figure trap, a deferred decision reported as made.
  Translation chrF against reference English and MSA; numbers preserved.
  Agenda      valid items, 3-4 word titles, both languages, resolvable citations.
  Speed       seconds per task type; peak MLX memory.

These are screening numbers on a small set the author wrote. Use them to pick
candidates, then confirm on the meeting evaluation (docs/MEETING_EVAL_KIT.md).

    python scripts/compare_llms.py                      # default model list
    python scripts/compare_llms.py --models mlx-community/gemma-4-e4b-it-4bit
    python scripts/compare_llms.py --report             # table from saved results
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from full_sight.config import settings  # noqa: E402
from full_sight.llm import backend, tasks  # noqa: E402
from full_sight.llm.verify import numbers_in  # noqa: E402
from full_sight.types import TranscriptSegment  # noqa: E402

EVALSET = ROOT / "data/eval/llm_compare/evalset.json"
OUT = ROOT / "data/experiments/llm-compare"
SUMMARY_REPEATS = 3
DEFAULT_MODELS = [
    "mlx-community/Qwen3-4B-Instruct-2507-4bit",
    "mlx-community/gemma-4-e2b-it-4bit",
    "mlx-community/gemma-4-e4b-it-4bit",
    "mlx-community/gemma-4-26b-a4b-it-4bit",
]


# --------------------------------------------------------------------------- #
# scoring helpers
# --------------------------------------------------------------------------- #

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


def has_value(text: str, value: float) -> bool:
    vals = numbers_in(text)
    # Either reading of a scaled amount counts: "7.9 million" holds 7.9 and 7.9e6.
    return any(abs(v - value) < 1e-6 * max(1, abs(value)) or abs(v - value * 1e6) < 1 for v in vals)


def arabic_share(text: str) -> float:
    ar = len(re.findall(r"[\u0600-\u06FF]", text))
    la = len(re.findall(r"[A-Za-z]", text))
    return ar / (ar + la) if ar + la else 0.0


def numbers_kept(src: str, out: str) -> bool:
    pool = numbers_in(out)
    return all(any(abs(v - w) < 1e-6 for w in pool) for v in numbers_in(src, strict=True))


def has_keyword(text: str, keywords: list[str]) -> bool:
    low = text.lower()
    return any(k.lower() in low for k in keywords)


_MONTHS = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
           "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
           "يناير": 1, "فبراير": 2, "مارس": 3, "أبريل": 4, "مايو": 5, "يونيو": 6, "يوليو": 7,
           "أغسطس": 8, "سبتمبر": 9, "أكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12,
           "nov": 11, "dec": 12, "jan": 1}


OWNER_ALIASES = {"khalid": ["خالد"], "mariam": ["مريم"], "omar": ["عمر"], "layla": ["ليلى", "ليلي"],
                 "saeed": ["سعيد"], "fatima": ["فاطمة", "فاطمه"]}


def owner_matches(pred: str, gold: str) -> bool:
    names = [gold.lower()] + OWNER_ALIASES.get(gold.lower(), [])
    return any(n in pred.lower() for n in names)


def due_matches(pred: str | None, gold: str | None) -> bool:
    if gold is None:
        return pred is None
    if not pred:
        return False
    g = gold.lower().split()
    p = pred.lower()
    month = next((_MONTHS[w] for w in g if w in _MONTHS), None)
    day = next((int(w) for w in g if w.isdigit()), None)
    pm = any(m in p for m, v in _MONTHS.items() if v == month) or (month and re.search(rf"\b0?{month}\b", p))
    pd = day is None or has_value(pred, day)
    return bool(pm and pd)


# --------------------------------------------------------------------------- #
# tasks
# --------------------------------------------------------------------------- #

def build_stores(evalset: dict, skip_missing: bool = False, doc_root: Path | None = None) -> dict:
    from full_sight.ingest.extract import extract_document
    from full_sight.retrieval.store import PassageStore

    root = (EVALSET.parent / evalset["doc_root"]).resolve()
    if doc_root is not None:
        root = doc_root.resolve()
    elif not root.exists():
        root = (ROOT.parent / "test files").resolve()
    stores = {}
    for name, topic in evalset["topics"].items():
        store = PassageStore()
        if skip_missing and not all((root / rel).exists() for rel in topic["docs"]):
            print(f"skipping documents of topic {name!r}: not found under {root}", flush=True)
            continue
        for rel in topic["docs"]:
            doc = extract_document(root / rel)
            if doc.error:
                raise SystemExit(f"{rel}: {doc.error}")
            store.add(doc.units)
        stores[name] = store
    return stores


def run_qa(evalset, stores, log):
    rows = []
    for name, topic in evalset["topics"].items():
        if name not in stores:
            continue
        sources = {Path(d).name for d in topic["docs"]}
        for item in topic["qa"]:
            t = time.monotonic()
            ans = tasks.answer_question(item["q"], stores[name])
            secs = time.monotonic() - t
            if item.get("unanswerable"):
                ok = not ans.available
            else:
                hit = any(has_value(ans.text, v) for v in item.get("values", [])) or \
                    has_keyword(ans.text, item.get("keywords", []))
                ok = ans.available and hit
            cited = any(any(s in c for s in sources) for c in ans.citations)
            rows.append({"topic": name, "q": item["q"], "unanswerable": bool(item.get("unanswerable")),
                         "available": ans.available, "answer": ans.text, "citations": ans.citations,
                         "correct": ok, "cited": cited, "seconds": secs,
                         "arabic": bool(re.search(r"[؀-ۿ]", item["q"]))})
            log(f"  qa {'✓' if ok else '✗'} {item['q'][:60]}")
    ans_rows = [r for r in rows if not r["unanswerable"]]
    un_rows = [r for r in rows if r["unanswerable"]]
    ar_rows = [r for r in ans_rows if r["arabic"]]
    return rows, {
        "qa_correct": sum(r["correct"] for r in ans_rows) / len(ans_rows),
        "qa_arabic_correct": sum(r["correct"] for r in ar_rows) / len(ar_rows) if ar_rows else None,
        "qa_declined_unanswerable": sum(r["correct"] for r in un_rows) / len(un_rows),
        "qa_cited_when_answering": (sum(r["cited"] for r in ans_rows if r["available"])
                                    / max(1, sum(r["available"] for r in ans_rows))),
        "qa_seconds": sum(r["seconds"] for r in rows) / len(rows),
    }


def run_summary(evalset, log):
    rows, agg = [], Counter()
    for name, topic in evalset["topics"].items():
        segs = [TranscriptSegment(id=f"{name}{i}", start=float(s), end=float(s) + 6, text=txt,
                                  speaker=spk, is_final=True)
                for i, (s, spk, txt) in enumerate(topic["transcript"])]
        t = time.monotonic()
        summary = tasks.summarise_meeting(segs)
        secs = time.monotonic() - t
        gold = topic["gold"]
        dec_text = [f"{en} {ar}" for en, ar in zip(summary.decisions_en, summary.decisions_ar + [""] * 50, strict=False)]
        for d in gold["decisions"]:
            agg["decisions_total"] += 1
            agg["decisions_found"] += any(
                (d["values"] and all(has_value(x, v) for v in d["values"])) or has_keyword(x, d["keywords"])
                for x in dec_text)
        for f in gold.get("forbidden_decisions", []):
            agg["deferred_reported_as_decided"] += any(
                re.search(p, x, re.I) for p in f["patterns"] for x in dec_text)
        everything = " ".join(dec_text + [f"{a.description_en} {a.description_ar} {a.due or ''}" for a in summary.actions])
        agg["trap_value_used"] += any(has_value(everything, v) for v in gold.get("forbidden_values", []))

        matched = set()
        for g in gold["actions"]:
            agg["actions_total"] += 1
            idx = next((i for i, a in enumerate(summary.actions) if i not in matched
                        and has_keyword(f"{a.description_en} {a.description_ar}", g["keywords"])), None)
            if idx is None:
                continue
            matched.add(idx)
            a = summary.actions[idx]
            agg["actions_found"] += 1
            if g["owner"] != "any":
                agg["owner_checked"] += 1
                if g["owner"] is None:
                    agg["owner_invented"] += a.owner is not None
                    agg["owner_correct"] += a.owner is None
                else:
                    agg["owner_correct"] += bool(a.owner and owner_matches(a.owner, g["owner"]))
                    agg["owner_wrong"] += bool(a.owner and not owner_matches(a.owner, g["owner"]))
            agg["due_checked"] += 1
            agg["due_correct"] += due_matches(a.due, g["due"])
        agg["actions_extra"] += len(summary.actions) - len(matched)
        codes = Counter(f["code"] for f in summary.flags)
        agg["numbers_not_in_transcript"] += codes["number_not_in_transcript"]
        agg["language_mismatch"] += codes["language_mismatch"]
        agg["empty_summary"] += not (summary.topics_en or summary.decisions_en or summary.actions)
        agg["summary_seconds"] += secs
        rows.append({"topic": name, "summary": {
            "topics_en": summary.topics_en, "decisions_en": summary.decisions_en,
            "decisions_ar": summary.decisions_ar,
            "actions": [{"en": a.description_en, "ar": a.description_ar, "owner": a.owner, "due": a.due}
                        for a in summary.actions],
            "flags": summary.flags}, "seconds": secs})
        log(f"  summary {name}: {len(summary.decisions_en)} decisions, {len(summary.actions)} actions, "
            f"{len(summary.flags)} flags, {secs:.1f}s")
    n = len(evalset["topics"])
    return rows, {
        "sum_decision_recall": agg["decisions_found"] / agg["decisions_total"],
        "sum_action_recall": agg["actions_found"] / agg["actions_total"],
        "sum_owner_accuracy": agg["owner_correct"] / max(1, agg["owner_checked"]),
        "sum_owner_invented": agg["owner_invented"] + agg["owner_wrong"],
        "sum_due_accuracy": agg["due_correct"] / max(1, agg["due_checked"]),
        "sum_extra_actions": agg["actions_extra"],
        "sum_unsupported_numbers": agg["numbers_not_in_transcript"],
        "sum_ar_en_mismatch": agg["language_mismatch"],
        "sum_trap_value_used": agg["trap_value_used"],
        "sum_deferred_as_decided": agg["deferred_reported_as_decided"],
        "sum_empty": agg["empty_summary"],
        "summary_seconds": agg["summary_seconds"] / n,
    }


def run_translation(evalset, log):
    rows = []
    for item in evalset["translation"]:
        out = {}
        for lang in ("en", "ar"):
            t = time.monotonic()
            out[lang] = tasks.translate_text(item["src"], lang)
            out[f"{lang}_s"] = time.monotonic() - t
        ref_ar = item["msa"]
        rows.append({
            "src": item["src"], "en": out["en"], "ar": out["ar"],
            "chrf_en": chrf(out["en"], item["en"]), "chrf_ar": chrf(out["ar"], ref_ar),
            # Outputs are read leniently: "الساعة العاشرة" correctly renders "الساعة عشر".
            "numbers_kept": numbers_kept(item["src"], out["en"]) and numbers_kept(item["src"], out["ar"]),
            "target_language_ok": arabic_share(out["ar"]) >= 0.5,
            "seconds": (out["en_s"] + out["ar_s"]) / 2,
        })
    log(f"  translation: chrF en {sum(r['chrf_en'] for r in rows) / len(rows):.1f}")
    return rows, {
        "tr_chrf_en": sum(r["chrf_en"] for r in rows) / len(rows),
        "tr_chrf_msa": sum(r["chrf_ar"] for r in rows) / len(rows),
        "tr_numbers_kept": sum(r["numbers_kept"] for r in rows) / len(rows),
        "tr_wrong_language": sum(not r["target_language_ok"] for r in rows),
        "tr_seconds": sum(r["seconds"] for r in rows) / len(rows),
    }


def run_agenda(evalset, stores, log):
    rows, items_total, good, cited, secs_total = [], 0, 0, 0, 0.0
    for name in evalset["topics"]:
        if name not in stores:
            continue
        t = time.monotonic()
        agenda = tasks.generate_agenda(stores[name], n_items=5)
        secs_total += time.monotonic() - t
        for a in agenda:
            items_total += 1
            words_ok = 3 <= len(a.title_en.split()) <= 5
            good += bool(a.title_en and a.title_ar and words_ok)
            cited += bool(a.citations)
        rows.append({"topic": name, "items": [{"en": a.title_en, "ar": a.title_ar, "citations": a.citations}
                                              for a in agenda]})
        log(f"  agenda {name}: {[a.title_en for a in agenda]}")
    n = len(evalset["topics"])
    return rows, {
        "ag_items_per_topic": items_total / n,
        "ag_well_formed": good / max(1, items_total),
        "ag_cited": cited / max(1, items_total),
        "ag_seconds": secs_total / n,
    }


# --------------------------------------------------------------------------- #

def use_model(repo: str) -> None:
    backend.unload_llm()
    backend._INSTANCE = None
    settings.llm_backend = "mlx"
    settings.llm_model = repo
    settings.sequential_models = False   # no ASR loaded in this process


def evaluate(repo: str, evalset: dict, stores: dict) -> dict:
    import mlx.core as mx

    use_model(repo)
    mx.random.seed(13)
    print(f"\n=== {repo}")
    t = time.monotonic()
    backend.load_llm().load()
    load_s = time.monotonic() - t
    mx.reset_peak_memory()
    log = lambda m: print(m, flush=True)  # noqa: E731
    out = {"model": repo, "load_seconds": load_s}
    details = {}
    for key, fn in (("qa", lambda: run_qa(evalset, stores, log)),
                    ("translation", lambda: run_translation(evalset, log)),
                    ("agenda", lambda: run_agenda(evalset, stores, log))):
        rows, metrics = fn()
        details[key] = rows
        out.update(metrics)
    # Summaries are long generations at temperature 0.2, so one draw can be
    # lucky or unlucky: repeat and average, counts become per-run means.
    runs = []
    details["summary"] = []
    for r in range(SUMMARY_REPEATS):
        mx.random.seed(100 + r)
        rows, metrics = run_summary(evalset, log)
        details["summary"].append(rows)
        runs.append(metrics)
    for k in runs[0]:
        out[k] = sum(m[k] for m in runs) / len(runs)
    out["peak_memory_gb"] = mx.get_peak_memory() / 1e9
    slug = repo.split("/")[-1]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{slug}.json").write_text(json.dumps({"metrics": out, "details": details}, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    backend.unload_llm()
    return out


COLUMNS = [
    ("qa_correct", "QA correct", "{:.0%}"), ("qa_arabic_correct", "QA Arabic", "{:.0%}"),
    ("qa_declined_unanswerable", "QA declines", "{:.0%}"), ("qa_cited_when_answering", "QA cited", "{:.0%}"),
    ("sum_decision_recall", "Decisions", "{:.0%}"), ("sum_action_recall", "Actions", "{:.0%}"),
    ("sum_owner_accuracy", "Owners", "{:.0%}"), ("sum_owner_invented", "Owner errors", "{:.1f}"),
    ("sum_due_accuracy", "Deadlines", "{:.0%}"), ("sum_unsupported_numbers", "Bad numbers", "{:.1f}"),
    ("sum_trap_value_used", "Trap 7.5", "{:.1f}"), ("sum_deferred_as_decided", "Deferred→decided", "{:.1f}"),
    ("sum_ar_en_mismatch", "AR≠EN", "{:.1f}"), ("sum_empty", "Failed summaries", "{:.1f}"), ("tr_chrf_en", "chrF EN", "{:.1f}"), ("tr_chrf_msa", "chrF MSA", "{:.1f}"),
    ("tr_numbers_kept", "Tr numbers", "{:.0%}"), ("tr_wrong_language", "MSA not Arabic", "{:.1f}"), ("ag_well_formed", "Agenda OK", "{:.0%}"),
    ("qa_seconds", "s/answer", "{:.1f}"), ("summary_seconds", "s/summary", "{:.1f}"),
    ("tr_seconds", "s/caption", "{:.2f}"), ("peak_memory_gb", "Peak GB", "{:.1f}"),
]


def report(results: list[dict]) -> str:
    head = "| Metric | " + " | ".join(r["model"].split("/")[-1] for r in results) + " |"
    sep = "|---|" + "---|" * len(results)
    lines = [head, sep]
    for key, label, fmt in COLUMNS:
        cells = []
        for r in results:
            v = r.get(key)
            cells.append("n/a" if v is None else fmt.format(v))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--report", action="store_true", help="only print the table from saved results")
    ap.add_argument("--out", type=Path, default=OUT, help="results folder (default: %(default)s)")
    ap.add_argument("--doc-root", type=Path, default=None, help="folder holding the topic document packs")
    ap.add_argument("--skip-missing-docs", action="store_true",
                    help="run QA and agenda only on topics whose documents are present")
    args = ap.parse_args()
    OUT = args.out

    if not args.report:
        evalset = json.loads(EVALSET.read_text(encoding="utf-8"))
        stores = build_stores(evalset, skip_missing=args.skip_missing_docs, doc_root=args.doc_root)
        for repo in args.models:
            evaluate(repo, evalset, stores)
    results = []
    for repo in args.models:
        p = OUT / f"{repo.split('/')[-1]}.json"
        if p.exists():
            results.append(json.loads(p.read_text(encoding="utf-8"))["metrics"])
    table = report(results)
    (OUT / "REPORT.md").write_text("# LLM comparison (development set)\n\n" + table + "\n", encoding="utf-8")
    print("\n" + table)


if __name__ == "__main__":
    main()
