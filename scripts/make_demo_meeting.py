#!/usr/bin/env python3
"""Build a small synthetic bilingual meeting so the pipeline is runnable today.

Real Emirati meeting recordings need consent and the Mixat terms; this generates
a stand-in from text-to-speech so every stage can be exercised, demonstrated and
smoke-tested before any of that is in place.

It writes:
  data/eval/demo/briefing.docx      an Arabic + English source document
  data/eval/demo/meeting.wav        a ~90s meeting with turns in both languages
  data/eval/demo/manifest.jsonl     per-utterance references, varieties, speakers
  data/eval/demo/questions.json     questions, including unanswerable ones

It is a scaffold for the plumbing, not evidence about Emirati speech: synthetic
speech has none of the dialect, overlap or channel noise that the real evaluation
must measure. Reported numbers must come from the annotated corpus.

    python scripts/make_demo_meeting.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "data" / "eval" / "demo"

# (speaker, variety, spoken text, MSA Arabic reference, English reference).
#
# Kept short and concrete so decisions, owners and an unanswerable question are
# all genuinely present in the audio. Both reference translations are written for
# every turn — without them the translation metric has nothing to score, and the
# turn in its own language is its own reference.
TURNS = [
    ("S1", "english",
     "Good morning. Today we review the digital services programme for the second quarter.",
     "صباح الخير. اليوم نراجع برنامج الخدمات الرقمية للربع الثاني.",
     None),
    ("S2", "msa",
     "شكرا لك. لدينا ثلاثة بنود على جدول الأعمال: الميزانية، ومنصة الخدمات، والتوظيف.",
     None,
     "Thank you. We have three items on the agenda: the budget, the services platform, and recruitment."),
    ("S1", "english",
     "Let us start with the budget. The allocation is fourteen million dirhams for this phase.",
     "لنبدأ بالميزانية. المبلغ المخصص أربعة عشر مليون درهم لهذه المرحلة.",
     None),
    ("S3", "msa",
     "نقترح تخصيص أربعة ملايين درهم لتطوير المنصة الرقمية.",
     None,
     "We propose allocating four million dirhams for developing the digital platform."),
    ("S2", "english",
     "I agree. So the decision is four million for the platform, and we confirm that today.",
     "أوافق. إذن القرار أربعة ملايين للمنصة، ونؤكد ذلك اليوم.",
     None),
    ("S1", "english",
     "Agreed. Fatima, please prepare the revised budget document before the fifteenth of next month.",
     "موافق. فاطمة، يرجى إعداد وثيقة الميزانية المعدلة قبل الخامس عشر من الشهر القادم.",
     None),
    ("S3", "msa",
     "حسنا، سأعد الوثيقة المحدثة قبل الخامس عشر من الشهر القادم.",
     None,
     "All right, I will prepare the updated document before the fifteenth of next month."),
    ("S2", "msa",
     "بالنسبة للتوظيف، نحتاج إلى مهندسي بيانات. لم نتخذ قرارا بشأن العدد بعد.",
     None,
     "As for recruitment, we need data engineers. We have not decided on the number yet."),
    ("S1", "english",
     "Right, we will defer the hiring numbers to the next meeting. Ahmed will circulate the minutes.",
     "حسنا، سنؤجل أعداد التوظيف إلى الاجتماع القادم. أحمد سيعمم المحضر.",
     None),
]

DOC_EN = """Digital Services Programme — Quarterly Briefing

Budget. The approved allocation for the current phase is fourteen million
dirhams. Of this, the platform development line is under review and a
recommendation of four million dirhams has been put forward.

Services platform. The unified services platform is in its second delivery
phase. Integration with the national identity service is complete; the payment
gateway remains outstanding.

Recruitment. The programme requires additional data engineering capacity. No
headcount has been approved for the current quarter.
"""

DOC_AR = """برنامج الخدمات الرقمية — إحاطة ربع سنوية

الميزانية. المبلغ المعتمد للمرحلة الحالية أربعة عشر مليون درهم. ويجري حاليا
مراجعة بند تطوير المنصة، وقد قُدّم اقتراح بتخصيص أربعة ملايين درهم.

منصة الخدمات. المنصة الموحدة في مرحلة التسليم الثانية. اكتمل الربط مع خدمة
الهوية الوطنية، ولا تزال بوابة الدفع قيد العمل.

التوظيف. يحتاج البرنامج إلى قدرات إضافية في هندسة البيانات. لم تُعتمد أي
وظائف للربع الحالي.
"""

QUESTIONS = [
    {"question": "What is the approved budget allocation for this phase?"},
    {"question": "كم المبلغ المقترح لتطوير المنصة؟"},
    {"question": "Who is preparing the revised budget document?"},
    {"question": "How many data engineers were approved?", "unavailable": True},
    {"question": "ما هو موعد انتهاء المشروع؟", "unavailable": True},
]

# macOS `say` voices, chosen per speaker so diarization has something to separate.
SAY_VOICES = {
    ("S1", "english"): "Daniel", ("S2", "english"): "Samantha",
    ("S1", "msa"): "Majed", ("S2", "msa"): "Majed", ("S3", "msa"): "Majed",
    ("S3", "english"): "Karen",
}
EDGE_VOICES = {
    ("S1", "english"): "en-GB-RyanNeural", ("S2", "english"): "en-US-AvaNeural",
    ("S3", "english"): "en-US-EmmaNeural",
    ("S1", "msa"): "ar-AE-FatimaNeural", ("S2", "msa"): "ar-AE-HamdanNeural",
    ("S3", "msa"): "ar-AE-FatimaNeural",
}


def make_document() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "briefing.docx"
    try:
        import docx
    except ImportError:
        path = OUT / "briefing.txt"
        path.write_text(DOC_EN + "\n\n" + DOC_AR, encoding="utf-8")
        print(f"  document (python-docx absent, wrote text): {path.name}")
        return path

    d = docx.Document()
    for body in (DOC_EN, DOC_AR):
        blocks = [b.strip() for b in body.split("\n\n") if b.strip()]
        d.add_heading(blocks[0], level=1)
        for b in blocks[1:]:
            d.add_paragraph(b)
    d.save(str(path))
    print(f"  document: {path.name}")
    return path


def synth_turn(text: str, key: tuple[str, str], dest: Path) -> Path | None:
    """Render one turn, preferring edge-tts (real Emirati voices) over `say`."""
    try:
        import asyncio

        import edge_tts

        voice = EDGE_VOICES.get(key, "en-US-AndrewNeural")
        mp3 = dest.with_suffix(".mp3")
        asyncio.run(edge_tts.Communicate(text, voice).save(str(mp3)))
        if mp3.exists() and mp3.stat().st_size > 0:
            return mp3
    except Exception as exc:
        print(f"    edge-tts unavailable ({type(exc).__name__}); using `say`")

    aiff = dest.with_suffix(".aiff")
    cmd = ["say", "-o", str(aiff)]
    voice = SAY_VOICES.get(key)
    if voice:
        cmd += ["-v", voice]
    cmd += ["--", text]
    if subprocess.run(cmd, capture_output=True).returncode == 0 and aiff.exists():
        return aiff
    return None


def build_audio() -> tuple[Path, list[dict]]:
    import numpy as np
    import soundfile as sf

    from full_sight.audio.sources import decode_to_pcm
    from full_sight.config import settings

    sr = settings.sample_rate
    tmp = OUT / "turns"
    tmp.mkdir(parents=True, exist_ok=True)

    pieces: list[np.ndarray] = []
    records: list[dict] = []
    clock = 0.0
    gap = np.zeros(int(0.45 * sr), dtype=np.float32)

    for i, (speaker, variety, text, ref_ar, ref_en) in enumerate(TURNS):
        print(f"    turn {i + 1}/{len(TURNS)} [{speaker}/{variety}]")
        rendered = synth_turn(text, (speaker, variety), tmp / f"turn{i:02d}")
        if rendered is None:
            print("      no TTS backend available; skipping turn")
            continue
        pcm = decode_to_pcm(rendered, sr)
        if pcm.size == 0:
            continue
        # Normalise each turn so no voice dominates the mix.
        peak = float(np.max(np.abs(pcm))) or 1.0
        pcm = (pcm / peak) * 0.85

        start = clock
        pieces.append(pcm)
        pieces.append(gap)
        clock += (len(pcm) + len(gap)) / sr

        records.append({
            "id": f"demo_u{i:03d}",
            "meeting": "demo01",
            "audio": "meeting.wav",
            "start": round(start, 3),
            "end": round(start + len(pcm) / sr, 3),
            "speaker": speaker,
            "variety": variety,
            "reference": text,
            # A turn already in the target language is its own reference, so the
            # metric measures a pass-through rather than skipping the turn.
            "translation_ar": ref_ar or (text if variety == "msa" else None),
            "translation_en": ref_en or (text if variety == "english" else None),
            "split": "test",
        })

    if not pieces:
        raise SystemExit("no audio produced: install edge-tts, or check `say`")

    audio_path = OUT / "meeting.wav"
    sf.write(audio_path, np.concatenate(pieces), sr)
    print(f"  audio: {audio_path.name} ({clock:.1f}s, {len(records)} turns)")
    return audio_path, records


def main() -> None:
    print("Building demo meeting…")
    make_document()
    _, records = build_audio()

    manifest = OUT / "manifest.jsonl"
    manifest.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    questions = OUT / "questions.json"
    questions.write_text(json.dumps(QUESTIONS, ensure_ascii=False, indent=2),
                         encoding="utf-8")

    print(f"  manifest: {manifest.name}")
    print(f"  questions: {questions.name}")
    print(f"\nWritten to {OUT}")
    print("\nNext:")
    print("  python scripts/demo.py                      # whole pipeline, headless")
    print("  python -m full_sight                        # web prototype")
    print(f"     then start capture from {OUT / 'meeting.wav'}")


if __name__ == "__main__":
    main()
