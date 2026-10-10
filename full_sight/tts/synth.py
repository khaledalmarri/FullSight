"""Audio summaries.

Two backends, both keyless:
  edge : Microsoft Edge's neural voices, including ar-AE (Emirati) — the "TTS
         API" of the proposal. Network egress, so it only ever receives text the
         user has approved.
  say  : macOS `say`, fully offline. Lower quality, but it keeps the whole
         pipeline runnable with no external service at all, which matters for
         the classification review the proposal flags (§5).

`synthesise` refuses unapproved text. The gate lives here, at the boundary that
leaves the device, rather than in the UI where it could be bypassed.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import subprocess
from pathlib import Path

from ..config import settings
from ..types import MeetingSummary

log = logging.getLogger(__name__)


class TTSError(RuntimeError):
    pass


# macOS ships Arabic voices under these names; the first present one is used.
_SAY_VOICES = {"ar": ("Majed", "Maged", "Tarik"), "en": ("Samantha", "Alex", "Daniel")}


def synthesise(
    text: str,
    language: str,
    out_path: str | Path,
    approved: bool = False,
    backend: str | None = None,
) -> Path:
    """Render `text` to an audio file. Requires `approved=True`."""
    if not approved:
        raise TTSError(
            "refusing to synthesise unapproved text: the user must review the "
            "summary before audio is generated (proposal §2)"
        )
    text = (text or "").strip()
    if not text:
        raise TTSError("nothing to synthesise")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    backend = backend or settings.tts_backend

    if backend == "edge":
        if not settings.external_tts_allowed:
            raise TTSError("External TTS requires deployment approval and FULL_SIGHT_EXTERNAL_TTS_ALLOWED=true; use the local say backend for prototype audio.")
        return _synth_edge(text, language, out_path)
    # The offline prototype fallback still fulfills the MP3 download contract.
    import tempfile
    if not shutil.which("ffmpeg"):
        raise TTSError("ffmpeg is required to export local speech as MP3")
    with tempfile.TemporaryDirectory(prefix="fullsight-tts-") as temp:
        source = _synth_say(text, language, Path(temp) / "speech.aiff")
        import soundfile as sf
        if sf.info(source).frames == 0:
            raise TTSError("Local speech service produced no audio; check macOS voice availability and process permissions")
        output = out_path.with_suffix(".mp3")
        subprocess.run(["ffmpeg", "-y", "-i", str(source), "-codec:a", "libmp3lame", str(output)],
                       check=True, capture_output=True, timeout=180)
    return output


def _synth_edge(text: str, language: str, out_path: Path) -> Path:
    import edge_tts

    voice = settings.tts_voice_ar if language == "ar" else settings.tts_voice_en
    out_path = out_path.with_suffix(".mp3")

    async def run() -> None:
        await edge_tts.Communicate(text, voice).save(str(out_path))

    try:
        asyncio.run(run())
    except RuntimeError:
        # Already inside a running loop (e.g. called from FastAPI): use a
        # dedicated one on this thread rather than fighting the outer loop.
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(run())
        finally:
            loop.close()

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise TTSError(f"edge-tts produced no audio for {language!r}")
    return out_path


def _synth_say(text: str, language: str, out_path: Path) -> Path:
    if not shutil.which("say"):
        raise TTSError("no TTS backend available: edge-tts failed and `say` is absent")

    voice = None
    try:
        installed = subprocess.run(
            ["say", "-v", "?"], capture_output=True, text=True, timeout=10
        ).stdout
        for candidate in _SAY_VOICES.get(language, ()):
            if candidate.lower() in installed.lower():
                voice = candidate
                break
    except Exception:
        pass

    if language == "ar" and not voice:
        raise TTSError("Install a supported Arabic macOS voice before generating Arabic audio")
    cmd = ["say", "-o", str(out_path)]
    if voice:
        cmd += ["-v", voice]
    cmd += ["--", text]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_path.exists():
        raise TTSError(f"`say` failed: {proc.stderr[:200]}")
    return out_path


def summary_to_speech_text(summary: MeetingSummary, language: str) -> str:
    """Flatten a summary into prose worth listening to.

    Spoken output needs headings and full sentences, not the bullet lists the UI
    shows; an unowned action is read as such rather than silently dropped.
    """
    ar = language == "ar"
    topics = summary.topics_ar if ar else summary.topics_en
    decisions = summary.decisions_ar if ar else summary.decisions_en

    L = {
        "intro": "ملخص الاجتماع." if ar else "Meeting summary.",
        "topics": "الموضوعات التي نوقشت:" if ar else "Topics discussed:",
        "decisions": "القرارات:" if ar else "Decisions:",
        "actions": "بنود العمل:" if ar else "Action items:",
        "no_decisions": "لم تُتخذ قرارات صريحة." if ar else "No explicit decisions were recorded.",
        "no_actions": "لم تُسجَّل بنود عمل." if ar else "No action items were recorded.",
        "owner": "المسؤول:" if ar else "Owner:",
        "no_owner": "بدون مسؤول محدد." if ar else "No owner was named.",
        "due": "الموعد:" if ar else "Due:",
        "end": "نهاية الملخص." if ar else "End of summary.",
    }

    parts: list[str] = [L["intro"]]

    if topics:
        parts.append(L["topics"])
        parts += [f"{i}. {t}" for i, t in enumerate(topics, 1)]

    parts.append(L["decisions"] if decisions else L["no_decisions"])
    parts += [f"{i}. {d}" for i, d in enumerate(decisions, 1)]

    if summary.actions:
        parts.append(L["actions"])
        for i, a in enumerate(summary.actions, 1):
            desc = a.description_ar if ar else a.description_en
            line = f"{i}. {desc}"
            line += f" {L['owner']} {a.owner}." if a.owner else f" {L['no_owner']}"
            line += f" {L['due']} {a.due or ('غير محدد' if ar else 'Not specified')}."
            parts.append(line)
    else:
        parts.append(L["no_actions"])

    parts.append(L["end"])
    return "\n".join(p.rstrip(".") + "." if not p.endswith((".", "؟", "!", ":")) else p
                     for p in parts)
