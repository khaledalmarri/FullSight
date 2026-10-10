#!/usr/bin/env python3
"""Run the whole pipeline headlessly, stage by stage.

Every stage of §2 in order, printing what it produced, so the end-to-end path can
be checked without the browser:

  documents -> agenda -> live transcription -> translation -> Q&A
            -> diarization -> summary -> approval -> audio

    python scripts/demo.py                      # uses data/eval/demo
    python scripts/demo.py --audio my.wav --docs brief.pdf notes.pptx
    python scripts/demo.py --fast               # skip the slow LLM stages
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEMO = ROOT / "data" / "eval" / "demo"


def rule(title: str) -> None:
    print(f"\n{'─' * 72}\n{title}\n{'─' * 72}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", default=None)
    ap.add_argument("--docs", nargs="*", default=None)
    ap.add_argument("--condition", default="baseline", choices=["baseline", "adapted"])
    ap.add_argument("--realtime", action="store_true",
                    help="replay at real time (needed for honest latency numbers)")
    ap.add_argument("--fast", action="store_true",
                    help="skip agenda, translation and summary")
    ap.add_argument("--no-tts", action="store_true")
    ap.add_argument("--language", default="ar", choices=["ar", "en"],
                    help="caption language for the simulated participant")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    audio = Path(args.audio) if args.audio else DEMO / "meeting.wav"
    if not audio.exists():
        raise SystemExit(
            f"no audio at {audio}. Run: python scripts/make_demo_meeting.py"
        )
    if args.docs:
        docs = [Path(d) for d in args.docs]
    else:
        docs = [p for p in (DEMO / "briefing.docx", DEMO / "briefing.txt") if p.exists()]

    from full_sight.audio.sources import FileSource
    from full_sight.session.meeting import manager

    session = manager.create(title="Demo meeting")
    session.asr_condition = args.condition
    host = session.join("host@example.ae", is_host=True)
    # A second participant reading translated captions, so the translation path
    # is actually exercised rather than skipped as unused.
    reader = session.join("reader@example.ae")
    if not args.fast:
        session.set_caption_language(reader.id, args.language)

    print(f"session {session.id} · condition={args.condition} · "
          f"host={host.account} · reader wants {args.language}")

    # ---------------- 1. documents ----------------
    rule("1 · Documents")
    if not docs:
        print("  (none)")
    for d in docs:
        doc = session.add_document(d)
        if doc.error:
            print(f"  ✗ {doc.filename}: {doc.error}")
        else:
            ocr = f", OCR on pages {doc.ocr_pages}" if doc.ocr_pages else ""
            print(f"  ✓ {doc.filename}: {len(doc.units)} units, "
                  f"{doc.chars} chars{ocr}")
    print(f"  indexed passages: {len(session.store)}")

    # ---------------- 2. agenda ----------------
    if not args.fast and len(session.store):
        rule("2 · Agenda")
        t0 = time.perf_counter()
        for item in session.build_agenda(n_items=4):
            print(f"  • {item.title_en}")
            print(f"    {item.title_ar}")
            if item.citations:
                print(f"    ← {', '.join(item.citations)}")
        print(f"  ({time.perf_counter() - t0:.1f}s)")

    # ---------------- 3. transcription ----------------
    rule(f"3 · Transcription  ({audio.name})")
    source = FileSource(audio, realtime=args.realtime)
    print(f"  {source.duration:.1f}s of audio, "
          f"{'real-time replay' if args.realtime else 'as fast as possible'}")

    t0 = time.perf_counter()
    session.start(source, record=True)
    while session.state == "live":
        time.sleep(0.4)
    elapsed = time.perf_counter() - t0

    for seg in session.segments:
        print(f"  [{seg.timestamp()}] ({seg.language}) {seg.text}")
    print(f"\n  {len(session.segments)} segments in {elapsed:.1f}s "
          f"(RTF {elapsed / max(source.duration, 1e-6):.2f})")
    if session.latency_stats():
        s = session.latency_stats()
        print(f"  caption latency: median {s['median_s']}s · p90 {s['p90_s']}s"
              + ("" if args.realtime else "   ← meaningless without --realtime"))

    if not session.segments:
        print("\n  No speech recognised; stopping here.")
        return

    # ---------------- 4. captions in the reader's language ----------------
    if not args.fast:
        rule(f"4 · Captions as the reader sees them ({args.language})")
        for seg in session.transcript_for(args.language):
            shown = seg["text"][args.language] or seg["text"]["original"]
            print(f"  [{seg['timestamp']}] {shown}")

    # ---------------- 5. questions ----------------
    rule("5 · Questions")
    import json as _json

    qfile = DEMO / "questions.json"
    if qfile.exists():
        spec = _json.loads(qfile.read_text(encoding="utf-8"))
        questions = [q["question"] if isinstance(q, dict) else q for q in spec]
    else:
        questions = ["What decisions were made?", "ما هي القرارات التي اتخذت؟"]

    for q in questions:
        a = session.ask(q)
        mark = "✓" if a.available else "∅"
        print(f"  {mark} {q}")
        print(f"      {a.text}")
        if a.citations:
            print(f"      ← {', '.join(a.citations)}")

    # ---------------- 6. speakers ----------------
    rule("6 · Speakers")
    found = session.diarize()
    if found:
        labels = sorted({s.speaker for s in session.segments if s.speaker})
        print(f"  {found} speakers: {', '.join(labels)}")
        if labels:
            session.map_speaker(labels[0], "chair@example.ae")
            print(f"  mapped {labels[0]} → chair@example.ae (asserted, not verified)")
    else:
        print("  diarization unavailable (pyannote not installed or model gated);"
              " captions stay unlabelled")

    # ---------------- 7. summary ----------------
    if not args.fast:
        rule("7 · Summary")
        s = session.build_summary()
        for label, en, ar in (("Topics", s.topics_en, s.topics_ar),
                              ("Decisions", s.decisions_en, s.decisions_ar)):
            print(f"  {label}:")
            for x in en:
                print(f"    • {x}")
            for x in ar:
                print(f"    • {x}")
            if not (en or ar):
                print("    (none recorded)")
        print("  Actions:")
        for a in s.actions:
            owner = a.owner or "no owner named"
            print(f"    • {a.description_en}  [{owner}]")
        if not s.actions:
            print("    (none recorded)")

        # ---------------- 8. approval + audio ----------------
        rule("8 · Approval and audio")
        try:
            session.synthesise_summary()
        except RuntimeError as exc:
            print(f"  correctly refused before approval: {exc}")
        session.approve_summary()
        print("  approved by reviewer")
        if args.no_tts:
            print("  (--no-tts: skipping synthesis)")
        else:
            try:
                for lang, path in session.synthesise_summary().items():
                    print(f"  {lang}: {Path(path).name}")
            except Exception as exc:
                print(f"  synthesis failed: {type(exc).__name__}: {exc}")

    # ---------------- export ----------------
    rule("Export")
    print(f"  {session.export()}")


if __name__ == "__main__":
    main()
