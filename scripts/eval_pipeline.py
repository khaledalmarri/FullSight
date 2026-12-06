"""Does better ASR give more reliable meeting outputs? The three-arm comparison.

For every meeting in the evaluation set, the same summariser (same Qwen model,
prompt and decoding) runs on three transcripts:
  human     the reference transcript you wrote
  original  unadapted Whisper, through the live streaming path
  adapted   Mixat-adapted Whisper, through the live streaming path

Then it writes *blinded* scoring sheets for bilingual reviewers. System labels
(A/B/C) are shuffled per meeting with a fixed seed; the key is a separate file
reviewers must not open.

Layout (data/eval/meetings/ by default; see docs/MEETING_EVAL_KIT.md):
  manifest.jsonl        {"meeting": "m01", "split": "test", "audio": "m01/audio.wav",
                         "reference": "m01/reference.jsonl", "facts": "m01/facts.json"}
  m01/reference.jsonl   {"start": 0.0, "end": 4.2, "speaker": "S1", "text": "..."} per line
  m01/facts.json        {"key_facts": ["..."], "decisions": ["..."],
                         "actions": [{"description": "...", "owner": null, "due": null}]}

Stages (each cached, so a rerun only does what is missing):
    python scripts/eval_pipeline.py transcribe     # ASR arms, live path, + WER vs reference
    python scripts/eval_pipeline.py summarise      # Qwen on all three transcripts
    python scripts/eval_pipeline.py sheets         # blinded CSVs for reviewers
    python scripts/eval_pipeline.py score --reviews r1.csv r2.csv   # metrics + agreement

Use --split dev while developing; the final numbers come from --split test once.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from full_sight.config import settings  # noqa: E402
from full_sight.types import TranscriptSegment  # noqa: E402

DEFAULT_DIR = ROOT / "data/eval/meetings"
ARMS = ("human", "original", "adapted")
DEFAULT_MODELS = {
    "original": "openai/whisper-large-v3-turbo",
    "adapted": str(ROOT / "models/whisper-large-v3-turbo-mixat-decoder-joined-clean"),
}
SEED = 13


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #

def load_meetings(root: Path, split: str) -> list[dict]:
    path = root / "manifest.jsonl"
    if not path.exists():
        sys.exit(f"no manifest at {path}; see docs/MEETING_EVAL_KIT.md")
    meetings = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            m = json.loads(line)
            if split == "all" or m.get("split") == split:
                meetings.append(m)
    if not meetings:
        sys.exit(f"no meetings with split={split!r} in {path}")
    return meetings


def read_segments(path: Path) -> list[TranscriptSegment]:
    """JSONL segments, or a plain .txt reference: one sentence per line, one speaker.

    Plain text is how references are corrected by hand. WER is computed on the
    whole meeting, so line breaks and timings do not affect it; the line number
    stands in for the time so the summariser still sees an ordered transcript.
    """
    if path.suffix == ".txt":
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [TranscriptSegment(id=f"ref{i}", start=float(i), end=float(i + 1), text=t, speaker="S01",
                                  is_final=True, asr_condition="human") for i, t in enumerate(lines)]
    segs = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if line.strip():
            r = json.loads(line)
            segs.append(TranscriptSegment(
                id=f"ref{i}", start=float(r["start"]), end=float(r["end"]), text=r["text"],
                speaker=r.get("speaker"), is_final=True, asr_condition="human"))
    return segs


def write_segments(path: Path, segs: list[TranscriptSegment]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(
        {"start": s.start, "end": s.end, "speaker": s.speaker, "text": s.text}, ensure_ascii=False)
        for s in segs), encoding="utf-8")


def out_dir(root: Path) -> Path:
    return root / "results"


# --------------------------------------------------------------------------- #
# stages
# --------------------------------------------------------------------------- #

def transcribe(root: Path, meetings: list[dict], models: dict[str, str]) -> None:
    import time

    from full_sight.asr.streaming import StreamingTranscriber
    from full_sight.asr.whisper_backend import WhisperASR
    from full_sight.audio.sources import decode_to_pcm
    from full_sight.eval.metrics import cer, wer

    report = []
    for arm in ("original", "adapted"):
        asr = None
        for m in meetings:
            dest = out_dir(root) / m["meeting"] / f"transcript_{arm}.jsonl"
            if not dest.exists():
                if asr is None:
                    asr = WhisperASR(models[arm], "transformers", condition=arm)
                    asr.load()
                audio = decode_to_pcm(root / m["audio"])
                tr = StreamingTranscriber(asr=asr)
                tr.partials = False

                class Source:
                    def frames(self, a=audio, n=int(settings.chunk_seconds * settings.sample_rate)):
                        for i in range(0, len(a), n):
                            yield a[i:i + n]

                started = time.monotonic()
                list(tr.run(Source()))
                write_segments(dest, tr.segments)
                print(f"{arm} {m['meeting']}: {len(tr.segments)} segments, "
                      f"{time.monotonic() - started:.0f}s for {len(audio) / settings.sample_rate:.0f}s audio")
            ref_path = root / m["reference"]
            if not ref_path.exists():
                # Drafting stage: transcripts exist to be corrected into references.
                print(f"  no reference yet for {m['meeting']}; WER skipped")
                continue
            ref = " ".join(s.text for s in read_segments(ref_path))
            hyp = " ".join(s.text for s in read_segments(dest))
            w = wer(ref, hyp)
            report.append({"meeting": m["meeting"], "arm": arm, "wer": w.rate, **w.to_dict(),
                           "cer": cer(ref, hyp), "model": models[arm]})
        if asr is not None:
            asr.unload()
    if not report:
        return
    path = out_dir(root) / "asr_wer.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for arm in ("original", "adapted"):
        rows = [r for r in report if r["arm"] == arm]
        if not rows:
            continue
        errs = sum(r["substitutions"] + r["deletions"] + r["insertions"] for r in rows)
        n = sum(r["reference_length"] for r in rows)
        print(f"{arm}: corpus WER {errs / n:.2%} over {len(rows)} meetings")


def summarise(root: Path, meetings: list[dict]) -> None:
    from full_sight.llm.tasks import summarise_meeting

    for m in meetings:
        for arm in ARMS:
            dest = out_dir(root) / m["meeting"] / f"summary_{arm}.json"
            if dest.exists():
                continue
            src = (root / m["reference"] if arm == "human"
                   else out_dir(root) / m["meeting"] / f"transcript_{arm}.jsonl")
            if not src.exists():
                print(f"skip {m['meeting']}/{arm}: run 'transcribe' first")
                continue
            summary = summarise_meeting(read_segments(src))
            dest.write_text(json.dumps(asdict(summary), ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"summarised {m['meeting']}/{arm}: {len(summary.decisions_en)} decisions, "
                  f"{len(summary.actions)} actions, {len(summary.flags)} flags")


def _labels(meeting: str) -> dict[str, str]:
    """Arm → blinded label, shuffled per meeting, reproducible."""
    rng = random.Random(f"{SEED}:{meeting}")
    letters = list("ABC")
    rng.shuffle(letters)
    return dict(zip(ARMS, letters, strict=True))


def sheets(root: Path, meetings: list[dict]) -> None:
    claims_rows, facts_rows, key = [], [], {}
    for m in meetings:
        labels = _labels(m["meeting"])
        key[m["meeting"]] = labels
        summaries = {}
        for arm in ARMS:
            path = out_dir(root) / m["meeting"] / f"summary_{arm}.json"
            if path.exists():
                summaries[arm] = json.loads(path.read_text(encoding="utf-8"))
        items = []
        for arm, s in summaries.items():
            for i, (en, ar) in enumerate(zip(s["decisions_en"], s["decisions_ar"] + [""] * 99, strict=False)):
                items.append((labels[arm], "decision", f"D{i + 1}", en, ar, "", ""))
            for i, a in enumerate(s["actions"]):
                items.append((labels[arm], "action", f"A{i + 1}", a["description_en"], a["description_ar"],
                              a.get("owner") or "Not specified", a.get("due") or "Not specified"))
            for i, (en, ar) in enumerate(zip(s["topics_en"], s["topics_ar"] + [""] * 99, strict=False)):
                items.append((labels[arm], "topic", f"T{i + 1}", en, ar, "", ""))
        items.sort(key=lambda r: (r[0], r[1], r[2]))
        for label, kind, item_id, en, ar, owner, due in items:
            claims_rows.append({
                "meeting": m["meeting"], "system": label, "item": item_id, "type": kind,
                "text_en": en, "text_ar": ar, "owner": owner, "due": due,
                "supported (yes/partial/no)": "", "critical_error (yes/no)": "",
                "ar_en_same_meaning (yes/no)": "", "notes": "",
            })
        facts = json.loads((root / m["facts"]).read_text(encoding="utf-8"))
        ref_items = ([("fact", f) for f in facts.get("key_facts", [])]
                     + [("decision", d) for d in facts.get("decisions", [])]
                     + [("action", a["description"] + f" | owner: {a.get('owner') or 'Not specified'}"
                         f" | due: {a.get('due') or 'Not specified'}") for a in facts.get("actions", [])])
        for n, (kind, text) in enumerate(ref_items, 1):
            row = {"meeting": m["meeting"], "ref_item": f"R{n}", "type": kind, "reference": text}
            for letter in "ABC":
                row[f"present_in_{letter} (yes/partial/no)"] = ""
            for letter in "ABC":
                # Every row has the column; only actions need it filled.
                row[f"owner_due_correct_in_{letter} (yes/no/na)"] = "" if kind == "action" else "na"
            facts_rows.append(row)

    d = out_dir(root)
    _write_csv(d / "review_claims.csv", claims_rows)
    _write_csv(d / "review_recall.csv", facts_rows)
    (d / "KEY_do_not_share_with_reviewers.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    print(f"wrote {d / 'review_claims.csv'} ({len(claims_rows)} items) and "
          f"{d / 'review_recall.csv'} ({len(facts_rows)} reference items).\n"
          "Give each reviewer their own copy of both files; keep the KEY file away from them.")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:   # BOM: Excel shows Arabic
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa between two reviewers' labels on the same items."""
    pairs = [(x, y) for x, y in zip(a, b, strict=False) if x and y]
    if not pairs:
        return None
    labels = sorted({x for p in pairs for x in p})
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    pe = sum((sum(x == lab for x, _ in pairs) / n) * (sum(y == lab for _, y in pairs) / n) for lab in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def score(root: Path, claim_reviews: list[Path], recall_reviews: list[Path]) -> None:
    key = json.loads((out_dir(root) / "KEY_do_not_share_with_reviewers.json").read_text())
    unblind = {m: {v: k for k, v in labels.items()} for m, labels in key.items()}
    norm = lambda v: v.strip().lower()  # noqa: E731
    result: dict = {"claims": {}, "recall": {}, "agreement": {}}

    reviews = [_read_csv(p) for p in claim_reviews]
    for r_i, rows in enumerate(reviews):
        stats: dict[str, dict] = defaultdict(lambda: defaultdict(float))
        for row in rows:
            if row["type"] == "topic":
                continue
            arm = unblind[row["meeting"]][row["system"]]
            sup = norm(row["supported (yes/partial/no)"])
            if not sup:
                continue
            s = stats[arm]
            s["claims"] += 1
            s["supported"] += sup == "yes"
            s["partial"] += sup == "partial"
            s["unsupported"] += sup == "no"
            s["critical_errors"] += norm(row["critical_error (yes/no)"]) == "yes"
            s["ar_en_mismatch"] += norm(row["ar_en_same_meaning (yes/no)"]) == "no"
        for s in stats.values():
            s["supported_precision"] = s["supported"] / s["claims"] if s["claims"] else None
        result["claims"][f"reviewer_{r_i + 1}"] = {a: dict(v) for a, v in stats.items()}
    if len(reviews) >= 2:
        col = "supported (yes/partial/no)"
        a = [norm(r[col]) for r in reviews[0] if r["type"] != "topic"]
        b = [norm(r[col]) for r in reviews[1] if r["type"] != "topic"]
        result["agreement"]["supported_kappa"] = _kappa(a, b)

    recall = [_read_csv(p) for p in recall_reviews]
    for r_i, rows in enumerate(recall):
        stats = defaultdict(lambda: defaultdict(float))
        for row in rows:
            for letter in "ABC":
                v = norm(row.get(f"present_in_{letter} (yes/partial/no)", ""))
                if not v:
                    continue
                arm = unblind[row["meeting"]][letter]
                s = stats[arm]
                s[f"{row['type']}_total"] += 1
                s[f"{row['type']}_found"] += v == "yes"
                od = norm(row.get(f"owner_due_correct_in_{letter} (yes/no/na)", ""))
                if row["type"] == "action" and od in ("yes", "no"):
                    s["owner_due_checked"] += 1
                    s["owner_due_correct"] += od == "yes"
        for s in stats.values():
            for kind in ("fact", "decision", "action"):
                if s.get(f"{kind}_total"):
                    s[f"{kind}_recall"] = s[f"{kind}_found"] / s[f"{kind}_total"]
            if s.get("owner_due_checked"):
                s["owner_due_accuracy"] = s["owner_due_correct"] / s["owner_due_checked"]
        result["recall"][f"reviewer_{r_i + 1}"] = {a: dict(v) for a, v in stats.items()}
    if len(recall) >= 2:
        cols = [f"present_in_{x} (yes/partial/no)" for x in "ABC"]
        a = [norm(r[c]) for r in recall[0] for c in cols]
        b = [norm(r[c]) for r in recall[1] for c in cols]
        result["agreement"]["recall_kappa"] = _kappa(a, b)

    flags = defaultdict(int)
    for m in key:
        for arm in ARMS:
            p = out_dir(root) / m / f"summary_{arm}.json"
            if p.exists():
                flags[arm] += len(json.loads(p.read_text())["flags"])
    result["automatic_flags"] = dict(flags)

    path = out_dir(root) / "pipeline_scores.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"saved {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["transcribe", "summarise", "sheets", "score"])
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--split", default="test", help="dev | test | all")
    ap.add_argument("--original-model", default=DEFAULT_MODELS["original"])
    ap.add_argument("--adapted-model", default=DEFAULT_MODELS["adapted"])
    ap.add_argument("--reviews", nargs="*", type=Path, default=[], help="filled review_claims.csv per reviewer")
    ap.add_argument("--recall", nargs="*", type=Path, default=[], help="filled review_recall.csv per reviewer")
    args = ap.parse_args()

    if args.stage == "score":
        score(args.dir, args.reviews, args.recall)
        return
    meetings = load_meetings(args.dir, args.split)
    if args.stage == "transcribe":
        transcribe(args.dir, meetings, {"original": args.original_model, "adapted": args.adapted_model})
    elif args.stage == "summarise":
        summarise(args.dir, meetings)
    else:
        sheets(args.dir, meetings)


if __name__ == "__main__":
    main()
