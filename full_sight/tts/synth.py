"""Audio summaries.

Three backends, all keyless:
  edge       : Microsoft Edge's neural voices, including ar-AE (Emirati) — the
               "TTS API" of the proposal. Network egress, so it only ever
               receives text the user has approved.
  say        : macOS `say`, fully offline. Lower quality, but it keeps the whole
               pipeline runnable with no external service at all, which matters
               for the classification review the proposal flags (§5).
  chatterbox : Resemble AI's Chatterbox Multilingual (MIT), fully offline on a
               GPU, Arabic and English, optionally in a cloned voice from a
               short reference clip (`tts_voice_reference`). The local backend
               on machines without `say`. Output carries Resemble's inaudible
               watermark, so the audio stays identifiable as synthetic.
  omnivoice  : k2-fsa's OmniVoice (Apache 2.0), fully offline on a GPU, Arabic
               and English in a voice cloned from a 3-10 s clip and its
               transcript. Arabic words it misreads get tashkeel from
               `tts_arabic_lexicon` first.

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
from ..device import empty_cache, inference_dtype, resolve_tts_backend, torch_device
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
    backend = resolve_tts_backend(backend or settings.tts_backend)

    if backend == "edge":
        if not settings.external_tts_allowed:
            raise TTSError("External TTS requires deployment approval and FULL_SIGHT_EXTERNAL_TTS_ALLOWED=true; use a local backend (say or chatterbox) for prototype audio.")
        return _synth_edge(text, language, out_path)
    # The offline backends still fulfil the MP3 download contract.
    import tempfile
    if not shutil.which("ffmpeg"):
        raise TTSError("ffmpeg is required to export local speech as MP3")
    with tempfile.TemporaryDirectory(prefix="fullsight-tts-") as temp:
        if backend == "chatterbox":
            source = _synth_chatterbox(text, language, Path(temp) / "speech.wav")
        elif backend == "omnivoice":
            source = _synth_omnivoice(text, language, Path(temp) / "speech.wav")
        else:
            source = _synth_say(text, language, Path(temp) / "speech.aiff")
        import soundfile as sf
        if sf.info(source).frames == 0:
            raise TTSError("Local speech service produced no audio; check the TTS backend's voice availability")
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


_CHUNK_CHARS = 250
"""Chatterbox degrades (skips or loops) on long inputs; summaries are read in
sentence-sized pieces and joined."""


def _speech_chunks(text: str, limit: int = _CHUNK_CHARS) -> list[str]:
    """Split at lines, then sentence ends, then spaces, keeping each piece short."""
    import re

    pieces: list[str] = []
    for line in (ln.strip() for ln in text.splitlines()):
        if not line:
            continue
        for sentence in re.split(r"(?<=[.!?؟،,;:])\s+", line):
            while len(sentence) > limit:
                cut = sentence.rfind(" ", 0, limit)
                cut = cut if cut > limit // 2 else limit
                pieces.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                pieces.append(sentence)
    # Merge short neighbours so prosody does not reset after every numbered item.
    merged: list[str] = []
    for p in pieces:
        if merged and len(merged[-1]) + 1 + len(p) <= limit:
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return merged


def _voice_reference(language: str) -> str | None:
    ref = (settings.tts_voice_reference_ar if language == "ar" else None) or settings.tts_voice_reference
    if ref is None:
        return None
    if not Path(ref).exists():
        raise TTSError(f"voice reference not found: {ref}")
    return str(ref)


def _synth_chatterbox(text: str, language: str, out_path: Path) -> Path:
    """Local synthesis, optionally in a cloned voice.

    Loaded per call and released afterwards: summaries are synthesised after a
    meeting, rarely, and the GPU's memory belongs to Whisper and the LLM.
    """
    try:
        import numpy as np
        import soundfile as sf
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    except ImportError as exc:
        raise TTSError("tts_backend='chatterbox' needs chatterbox-tts: "
                       "pip install --no-deps -r requirements-voice.txt") from exc

    reference = _voice_reference(language)
    lang = "ar" if language == "ar" else "en"
    log.info("synthesising %s with chatterbox (%s voice)", lang, "cloned" if reference else "default")
    model = ChatterboxMultilingualTTS.from_pretrained(device=torch_device())
    if settings.tts_voice_adapter is not None:
        from .voice_adapter import apply_adapter

        if not Path(settings.tts_voice_adapter).is_dir():
            raise TTSError(f"voice adapter not found: {settings.tts_voice_adapter}")
        info = apply_adapter(model.t3.tfmr, settings.tts_voice_adapter)
        trained_ref = info.get("references", {}).get(lang)
        if reference and trained_ref and Path(trained_ref).resolve() != Path(reference).resolve():
            log.warning("voice adapter was trained with reference %s but %s is configured", trained_ref, reference)
    try:
        gap = np.zeros(int(0.25 * model.sr), dtype=np.float32)
        parts: list[np.ndarray] = []
        with torch.inference_mode():
            for chunk in _speech_chunks(text):
                kwargs = {"language_id": lang}
                if reference:
                    kwargs["audio_prompt_path"] = reference
                wav = model.generate(chunk, **kwargs)
                parts += [wav.squeeze().float().cpu().numpy(), gap]
        if not parts:
            raise TTSError("nothing to synthesise")
        sf.write(out_path, np.concatenate(parts), model.sr)
    finally:
        del model
        empty_cache()
    return out_path


def load_lexicon(path: str | Path | None) -> dict[str, str]:
    """`word diacritised` pairs, one per line; # starts a comment."""
    if path is None or not Path(path).exists():
        return {}
    pairs = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields = line.split("#", 1)[0].split()
        if len(fields) == 2:
            pairs[fields[0]] = fields[1]
    return pairs


def apply_lexicon(text: str, lexicon: dict[str, str]) -> str:
    """Swap in each listed word's diacritised form, as a whole word, also after و or ف."""
    import re

    if not lexicon:
        return text
    words = "|".join(sorted(map(re.escape, lexicon), key=len, reverse=True))
    pattern = re.compile(rf"(?<![\wً-ْ])([وف]?)({words})(?![\wً-ْ])")
    return pattern.sub(lambda m: m.group(1) + lexicon[m.group(2)], text)


def _reference_text(reference: str) -> str:
    sidecar = Path(reference).with_suffix(".txt")
    if not sidecar.exists():
        raise TTSError(f"omnivoice needs the transcript of {reference} in {sidecar}")
    return " ".join(sidecar.read_text(encoding="utf-8").split())


def _synth_omnivoice(text: str, language: str, out_path: Path) -> Path:
    """Local synthesis in a cloned voice; loaded per call like chatterbox."""
    try:
        import numpy as np
        import soundfile as sf
        import torch
        from omnivoice import OmniVoice
    except ImportError as exc:
        raise TTSError("tts_backend='omnivoice' needs omnivoice: pip install omnivoice") from exc

    reference = _voice_reference(language)
    if reference is None:
        raise TTSError("omnivoice needs a voice reference: set FULL_SIGHT_TTS_VOICE_REFERENCE(_AR)")
    ref_text = _reference_text(reference)
    if language == "ar":
        text = apply_lexicon(text, load_lexicon(settings.tts_arabic_lexicon))
    log.info("synthesising %s with omnivoice", language)
    device = torch_device()
    # float16 on Apple's MPS stalls in a dtype-cast loop once text passes a
    # sentence or two (40+ CPU-minutes, no audio); float32 runs at about real time.
    dtype = torch.float32 if device == "mps" else inference_dtype(device)
    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=device, dtype=dtype)
    sr = 24000
    try:
        prompt = model.create_voice_clone_prompt(ref_audio=reference, ref_text=ref_text)
        gap = np.zeros(int(0.25 * sr), dtype=np.float32)
        parts: list[np.ndarray] = []
        for chunk in _speech_chunks(text):
            torch.manual_seed(settings.tts_seed)
            audio = model.generate(text=chunk, voice_clone_prompt=prompt)
            parts += [np.asarray(audio[0], dtype=np.float32), gap]
        if not parts:
            raise TTSError("nothing to synthesise")
        sf.write(out_path, np.concatenate(parts), sr)
    finally:
        del model
        empty_cache()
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
