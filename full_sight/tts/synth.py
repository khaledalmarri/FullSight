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
import threading
from pathlib import Path

from ..config import settings
from ..device import empty_cache, inference_dtype, resolve_tts_backend, torch_device
from ..types import MeetingSummary

log = logging.getLogger(__name__)


class TTSError(RuntimeError):
    pass


# macOS ships Arabic voices under these names; the first present one is used.
_SAY_VOICES = {"ar": ("Majed", "Maged", "Tarik"), "en": ("Samantha", "Alex", "Daniel")}


_GPU_LOCK = threading.Lock()
"""One local synthesis at a time. Two threads encoding to the Metal device at
once abort the whole process ("A command encoder is already encoding to this
command buffer"), taking the server down with it."""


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
    with _GPU_LOCK, tempfile.TemporaryDirectory(prefix="fullsight-tts-") as temp:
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


_OMNIVOICE_LANG = {"en": "en"}
"""Language hint per summary language. Arabic gets none: OmniVoice's Standard
Arabic hint ("arb") took about 20x longer to synthesise on MPS (27 min vs 75 s)."""

_OMNIVOICE_CHUNK_CHARS = 420
"""About 25-30 s of speech: below OmniVoice's own 30 s split threshold."""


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
        # Long chunks: OmniVoice keeps intonation across up to ~30 s of speech
        # and splits longer text itself. Sentence-sized pieces restarted the
        # prosody every sentence and sounded robotic. Naming the language
        # improves pronunciation (OmniVoice docs).
        for chunk in _speech_chunks(text, limit=_OMNIVOICE_CHUNK_CHARS):
            torch.manual_seed(settings.tts_seed)
            audio = model.generate(text=chunk, voice_clone_prompt=prompt, language=_OMNIVOICE_LANG.get(language))
            parts += [np.asarray(audio[0], dtype=np.float32), gap]
        if not parts:
            raise TTSError("nothing to synthesise")
        sf.write(out_path, np.concatenate(parts), sr)
    finally:
        del model
        empty_cache()
    return out_path


_ORDINALS = {
    "en": ["First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth", "Ninth", "Tenth"],
    "ar": ["أولاً", "ثانياً", "ثالثاً", "رابعاً", "خامساً", "سادساً", "سابعاً", "ثامناً", "تاسعاً", "عاشراً"],
}


def _ordinal(i: int, ar: bool) -> str:
    words = _ORDINALS["ar" if ar else "en"]
    return words[i] if i < len(words) else ("وبعد ذلك" if ar else "Next")


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "؟", "!", "?")) else f"{text.rstrip('.،,;:')}."


def summary_to_speech_text(summary: MeetingSummary, language: str) -> str:
    """Turn an approved summary into something a person would say aloud.

    Read as connected sentences, one paragraph per section: a numbered list
    ("Topics discussed: 1. Budget. 2. Timeline.") sounds mechanical however good
    the voice. The overview paragraph is read when there is one; otherwise the
    topics are joined into one sentence. An unowned action is read as such
    rather than silently dropped, and each language reads its own deadline.
    """
    ar = language == "ar"
    topics = summary.topics_ar if ar else summary.topics_en
    decisions = [d for d in (summary.decisions_ar if ar else summary.decisions_en) if d.strip()]
    overview = (summary.overview_ar if ar else summary.overview_en).strip()

    paragraphs: list[str] = ["ملخص الاجتماع." if ar else "Meeting summary."]

    if overview:
        paragraphs.append(_sentence(overview))
    elif topics:
        joined = "، و".join([", ".join(topics[:-1]), topics[-1]]) if ar and len(topics) > 1 else (
            ", and ".join([", ".join(topics[:-1]), topics[-1]]) if len(topics) > 1 else topics[0])
        paragraphs.append(_sentence(("ناقش الاجتماع: " if ar else "The meeting covered ") + joined))

    if not decisions:
        paragraphs.append("لم تُتخذ قرارات صريحة." if ar else "No explicit decisions were recorded.")
    elif len(decisions) == 1:
        paragraphs.append(_sentence(("تقرّر ما يلي: " if ar else "One decision was made: ") + decisions[0]))
    else:
        intro = "تقرّر ما يلي." if ar else f"The meeting made {len(decisions)} decisions."
        paragraphs.append(" ".join([intro] + [_sentence(f"{_ordinal(i, ar)}، {d}" if ar else f"{_ordinal(i, ar)}, {d}")
                                              for i, d in enumerate(decisions)]))

    if summary.actions:
        n = len(summary.actions)
        intro = ("بنود العمل." if ar else
                 ("There is one action item." if n == 1 else f"There are {n} action items."))
        lines = [intro]
        for i, a in enumerate(summary.actions):
            desc = (a.description_ar if ar else a.description_en).strip().rstrip(".")
            due = (a.due_ar if ar else a.due_en) or a.due
            if ar:
                line = f"{_ordinal(i, ar)}، {desc}" if n > 1 else desc
                line += f"، والمسؤول عنه {a.owner}" if a.owner else "، ولم يُحدَّد مسؤول بعد"
                line += f"، بحلول {due}" if due else ""
            else:
                line = f"{_ordinal(i, ar)}, {desc}" if n > 1 else desc
                line += f", assigned to {a.owner}" if a.owner else ""
                line += f", by {due}" if due else ""
                line += "" if a.owner else ". No owner has been named yet"
            lines.append(_sentence(line))
        paragraphs.append(" ".join(lines))
    else:
        paragraphs.append("لم تُسجَّل بنود عمل." if ar else "No action items were recorded.")

    paragraphs.append("انتهى الملخص." if ar else "That is the end of the summary.")
    text = "\n".join(paragraphs)
    if ar:
        from .numbers_ar import spell_numbers_ar

        text = spell_numbers_ar(text)
    else:
        # "AED" is otherwise spelled out letter by letter.
        import re

        amount = r"(\d(?:[\d,]*\d)?(?:\.\d+)?)"
        text = re.sub(rf"\bAED\s*{amount}", r"\1 dirhams", text)
        text = re.sub(rf"{amount}\s*AED\b", r"\1 dirhams", text)
    return text
