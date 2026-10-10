"""Run the experiment: the same pipeline under each speech-model condition.

    python -m full_sight.eval.run_eval --manifest data/eval/manifest.jsonl \
        --conditions baseline adapted

This is the comparison the project exists to make (§4): hold everything else
fixed, vary the speech model, and report both the ASR metrics and the downstream
measures that depend on them. Conditions run sequentially and each releases its
weights, so both arms fit the memory budget.

Downstream stages are opt-in flags because they cost LLM time: --translate,
--qa (with a question file), --summarise.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from ..asr.whisper_backend import load_asr, unload_all
from ..config import settings
from ..types import TranscriptSegment, _uid
from .dataset import EvalUtterance, check_split_disjoint, load_manifest
from .metrics import cer, citation_support, wer_by_variety

log = logging.getLogger(__name__)


def run_asr(utterances: list[EvalUtterance], condition: str) -> dict:
    """Transcribe every utterance under one condition."""
    asr = load_asr(condition)
    asr.load()

    rows, triples, rtfs = [], [], []
    for i, u in enumerate(utterances, 1):
        audio = u.load_audio()
        seconds = len(audio) / settings.sample_rate
        t0 = time.perf_counter()
        result = asr.transcribe(audio)
        elapsed = time.perf_counter() - t0
        # Real-time factor: the honest cost figure for a live captioning claim.
        if seconds > 0:
            rtfs.append(elapsed / seconds)

        rows.append({
            "id": u.id, "meeting": u.meeting, "speaker": u.speaker,
            "variety": u.variety, "seconds": round(seconds, 2),
            "reference": u.reference, "hypothesis": result.text,
            "detected_language": result.language,
            "avg_logprob": result.avg_logprob,
            "decode_seconds": round(elapsed, 3),
            "cer": round(cer(u.reference, result.text), 4),
        })
        triples.append((u.reference, result.text, u.variety))
        if i % 10 == 0 or i == len(utterances):
            log.info("[%s] %d/%d", condition, i, len(utterances))

    report = wer_by_variety(triples)
    return {
        "condition": condition,
        "model_id": asr.model_id,
        "backend": asr.backend,
        "n_utterances": len(utterances),
        "audio_seconds": round(sum(r["seconds"] for r in rows), 1),
        "real_time_factor": {
            "mean": round(sum(rtfs) / len(rtfs), 3) if rtfs else None,
            "max": round(max(rtfs), 3) if rtfs else None,
        },
        "asr": report.to_dict(),
        "rows": rows,
    }


def run_translation(rows: list[dict], utterances: list[EvalUtterance]) -> dict:
    """Score translation of the *recognised* text, not the reference.

    That is the point of the comparison: a translation is only as good as the
    transcript it starts from, so errors must be allowed to propagate.
    """
    from ..llm.tasks import translate_text

    refs = {u.id: u for u in utterances}
    scored = {"ar": [], "en": []}
    details = []

    for row in rows:
        u = refs[row["id"]]
        for target, gold in (("ar", u.translation_ar), ("en", u.translation_en)):
            if not gold:
                continue
            hyp = translate_text(row["hypothesis"], target)
            c = cer(gold, hyp)
            scored[target].append(c)
            details.append({"id": u.id, "target": target,
                            "reference": gold, "hypothesis": hyp, "cer": round(c, 4)})

    return {
        "n": len(details),
        "cer_by_target": {
            k: round(sum(v) / len(v), 4) for k, v in scored.items() if v
        },
        "note": "Translation is scored on ASR output, so ASR errors propagate by design.",
        "details": details,
    }


def run_qa(rows: list[dict], questions_path: Path) -> dict:
    """Answer questions against the transcript produced by this condition.

    The transcript is the only evidence, so a question answerable from clean
    speech but not from a degraded transcript is exactly the downstream effect
    the project is testing for.
    """
    from ..llm.tasks import answer_question
    from ..retrieval.store import PassageStore

    spec = json.loads(questions_path.read_text(encoding="utf-8"))
    questions = spec if isinstance(spec, list) else spec.get("questions", [])
    gold = {
        q["question"]: q.get("citations", [])
        for q in questions if isinstance(q, dict) and q.get("citations")
    }

    store = PassageStore()
    clock = 0.0
    for row in rows:
        if not row["hypothesis"].strip():
            clock += row["seconds"]
            continue
        seg = TranscriptSegment(
            id=_uid("seg"), start=clock, end=clock + row["seconds"],
            text=row["hypothesis"], is_final=True,
        )
        clock += row["seconds"]
        store.add_transcript_segment(seg)

    answers, details = [], []
    for q in questions:
        text = q["question"] if isinstance(q, dict) else str(q)
        a = answer_question(text, store)
        answers.append(a)
        details.append({
            "question": text, "available": a.available, "answer": a.text,
            "citations": a.citations,
            "expected_unavailable": bool(isinstance(q, dict) and q.get("unavailable")),
        })

    stats = citation_support(answers, gold=gold or None)
    # Questions marked unanswerable test whether the system declines when it
    # should — the behaviour the QA prompt is built around.
    traps = [d for d in details if d["expected_unavailable"]]
    if traps:
        stats["correct_declines"] = sum(1 for d in traps if not d["available"])
        stats["n_unanswerable"] = len(traps)
    return {**stats, "details": details}


def run_summary(rows: list[dict]) -> dict:
    from ..llm.tasks import summarise_meeting

    clock = 0.0
    segments = []
    for row in rows:
        if row["hypothesis"].strip():
            segments.append(TranscriptSegment(
                id=_uid("seg"), start=clock, end=clock + row["seconds"],
                text=row["hypothesis"], speaker=row.get("speaker"), is_final=True,
            ))
        clock += row["seconds"]

    s = summarise_meeting(segments)
    return {
        "n_topics": len(s.topics_en or s.topics_ar),
        "n_decisions": len(s.decisions_en or s.decisions_ar),
        "n_actions": len(s.actions),
        "actions_with_owner": sum(1 for a in s.actions if a.owner),
        "bilingual_complete": (
            len(s.topics_ar) == len(s.topics_en)
            and len(s.decisions_ar) == len(s.decisions_en)
        ),
        "summary": {
            "topics_ar": s.topics_ar, "topics_en": s.topics_en,
            "decisions_ar": s.decisions_ar, "decisions_en": s.decisions_en,
            "actions": [
                {"description_en": a.description_en, "description_ar": a.description_ar,
                 "owner": a.owner, "citations": a.citations}
                for a in s.actions
            ],
        },
        "note": "Counts are coverage indicators. Factual accuracy, decision "
                "correctness and action ownership are scored by bilingual annotators.",
    }


# --------------------------------------------------------------------------- #

def _wer_cell(by_variety: dict, variety: str) -> str:
    """One cell of the summary table; an em dash where the variety is absent."""
    if variety not in by_variety:
        return "—"
    return f"{by_variety[variety]['wer']:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(settings.eval_dir / "manifest.jsonl"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--conditions", nargs="+", default=["baseline"],
                    choices=["baseline", "adapted"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--translate", action="store_true",
                    help="score translation of the recognised text")
    ap.add_argument("--qa", type=str, default=None,
                    help="JSON file of questions to answer from each transcript")
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--out", default=str(settings.eval_dir / "results.json"))
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    utterances = load_manifest(args.manifest, split=args.split)
    if args.limit:
        utterances = utterances[: args.limit]
    if not utterances:
        raise SystemExit(f"no utterances in split {args.split!r}")

    # Report the split's integrity with the results; a leak invalidates them.
    integrity = check_split_disjoint(load_manifest(args.manifest))
    if not integrity["disjoint"]:
        log.warning("SPLIT LEAK — held-out claim is compromised: %s", integrity["leaks"])

    results = {
        "manifest": str(args.manifest),
        "split": args.split,
        "split_integrity": integrity,
        "config": {
            "embedding_model": settings.embedding_model,
            "llm_model": settings.llm_model,
            "llm_backend": settings.llm_backend,
            "window_seconds": settings.window_seconds,
            "commit_seconds": settings.commit_seconds,
            "retrieval_top_k": settings.retrieval_top_k,
            "retrieval_min_score": settings.retrieval_min_score,
        },
        "conditions": {},
    }

    for condition in args.conditions:
        log.info("=== condition: %s ===", condition)
        try:
            block = run_asr(utterances, condition)
        except (ValueError, FileNotFoundError) as exc:
            log.error("skipping %s: %s", condition, exc)
            results["conditions"][condition] = {"error": str(exc)}
            continue

        if args.translate:
            log.info("[%s] translation", condition)
            block["translation"] = run_translation(block["rows"], utterances)
        if args.qa:
            log.info("[%s] question answering", condition)
            block["qa"] = run_qa(block["rows"], Path(args.qa))
        if args.summarise:
            log.info("[%s] summary", condition)
            block["summary"] = run_summary(block["rows"])

        results["conditions"][condition] = block
        unload_all()  # free this arm before loading the next

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nwrote {out}\n")
    print(f"{'condition':<12}{'overall WER':>12}{'emirati':>10}{'msa':>8}"
          f"{'english':>10}{'code-sw':>10}{'RTF':>8}")
    print("-" * 70)
    for name, block in results["conditions"].items():
        if "error" in block:
            print(f"{name:<12}{'(skipped)':>12}  {block['error'][:40]}")
            continue
        a = block["asr"]
        bv = a["by_variety"]
        rtf = block["real_time_factor"]["mean"]
        print(f"{name:<12}{a['overall']['wer']:>12.3f}"
              f"{_wer_cell(bv, 'emirati'):>10}{_wer_cell(bv, 'msa'):>8}"
              f"{_wer_cell(bv, 'english'):>10}{_wer_cell(bv, 'code_switched'):>10}"
              f"{(f'{rtf:.2f}' if rtf else '—'):>8}")


if __name__ == "__main__":
    main()
