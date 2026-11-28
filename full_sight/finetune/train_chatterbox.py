"""Fine-tune Chatterbox Multilingual on your own voice, so summaries keep your accent.

    python -m full_sight.finetune.train_chatterbox --recordings "my voice" \\
        --reference ar data/voice/me-ar-mid.wav --reference en data/voice/me-en-mid.wav \\
        --output models/chatterbox-me

Three kinds of recording are accepted. A --passage is one long reading of a
script file: it is cut at pauses into 3-12 s pieces, and each piece's text is
taken from the script by aligning the live ASR's transcript to it, so the
training text is what the script says, not what the ASR heard. A --recordings
folder holds many passages as recording/N.wav beside script/N.txt; each
script's "### n." heading gives its variety, and --varieties picks which train
(MSA and English by default, so Arabic summaries keep an MSA delivery). A --clips folder
holds numbered recordings (01.wav, 02.wav, ...) beside a script.txt with one
line per recording, the format of docs/voice-scripts.

Only T3, the model that turns text into speech tokens and so carries accent and
delivery, is adapted, through LoRA on its Llama backbone. The vocoder (S3Gen)
and voice encoder stay frozen; timbre still comes from the reference clip,
which is the same one at training and at synthesis. The loss is next-token
cross-entropy on the speech tokens of the recording, conditioned on its text.

The last piece of each language is held out; its loss is logged so memorising
the few minutes of training audio shows up as a rising validation loss. An
adapter is saved at each --save-at step with test sentences rendered beside it,
so the steps can be compared by ear. Set FULL_SIGHT_TTS_VOICE_ADAPTER to the
chosen step's folder.

Recordings of a voice are biometric data: train only on your own voice or one
whose owner has consented. models/ and data/voice/ are git-ignored.
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..eval.metrics import normalise_for_scoring

log = logging.getLogger(__name__)

SR = 16000
TEST_TEXT = {
    "en": "Here's a quick summary of today's meeting. The team agreed to finalise the revised budget by "
          "next Thursday, and Khaled will share the updated figures with everyone before then.",
    "ar": "هذا ملخص سريع لاجتماع اليوم. اتفق الفريق على إنهاء الميزانية المعدلة قبل يوم الخميس القادم، "
          "وسيشارك خالد الأرقام المحدثة مع الجميع قبل ذلك.",
}


@dataclass
class Piece:
    language: str
    audio: np.ndarray  # 16 kHz mono float32
    text: str
    source: str


def script_text(path: Path) -> str:
    """The spoken text of a script file: markdown headings, > notes and --- rules dropped."""
    lines = [s.strip() for s in path.read_text(encoding="utf-8").splitlines()]
    return " ".join(s for s in lines if s and not s.startswith(("#", ">")) and s.strip("-*_ "))


def pause_cuts(audio: np.ndarray, min_s: float = 3.0, max_s: float = 12.0) -> list[tuple[int, int]]:
    """Cut at pauses into pieces of min_s-max_s, preferring the longest pause in range."""
    frame = SR // 50  # 20 ms
    energy = np.array([np.sqrt((audio[p:p + frame] ** 2).mean() + 1e-12) for p in range(0, len(audio) - frame, frame)])
    db = 20 * np.log10(energy / energy.max())
    silent = db < np.percentile(db, 20) + 6
    # score each frame by the length of the silent run it sits in
    run = np.zeros(len(silent))
    i = 0
    while i < len(silent):
        if silent[i]:
            j = i
            while j < len(silent) and silent[j]:
                j += 1
            run[(i + j) // 2] = j - i
            i = j
        else:
            i += 1
    spans, start = [], 0
    while (len(audio) - start) / SR > max_s:
        lo, hi = start // frame + int(min_s * 50), start // frame + int(max_s * 50)
        k = lo + int(np.argmax(run[lo:hi]))
        spans.append((start, k * frame))
        start = k * frame
    spans.append((start, len(audio)))
    return spans


def align_pieces(language: str, words: list[str], hyps: list[str]) -> list[str]:
    """Give each audio piece the script words it covers, using its ASR transcript."""
    arabic = language == "ar"
    ref = [normalise_for_scoring(w, arabic) for w in words]
    hyp, owner = [], []
    for n, h in enumerate(hyps):
        for w in normalise_for_scoring(h, arabic).split():
            hyp.append(w)
            owner.append(n)
    assigned = [None] * len(words)
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes():
        if op in ("equal", "replace") and j2 > j1:
            for k in range(i1, i2):
                assigned[k] = owner[j1 + (k - i1) * (j2 - j1) // (i2 - i1)]
    # unheard words and punctuation-only tokens join the piece before them; keep the order monotonic
    last = 0
    for k in range(len(words)):
        last = max(last, assigned[k] if assigned[k] is not None else last)
        assigned[k] = last
    texts = [[] for _ in hyps]
    for w, n in zip(words, assigned, strict=True):
        texts[n].append(w)
    return [" ".join(t) for t in texts]


def load_passage(language: str, audio_path: Path, script_path: Path, asr) -> list[Piece]:
    from ..audio.sources import decode_to_pcm

    audio = decode_to_pcm(audio_path)
    spans = pause_cuts(audio)
    hyps = [asr.transcribe(audio[a:b], language=language).text for a, b in spans]
    texts = align_pieces(language, script_text(script_path).split(), hyps)
    pieces = []
    for (a, b), text, hyp in zip(spans, texts, hyps, strict=True):
        if not text:
            continue
        pieces.append(Piece(language, audio[a:b], text, f"{audio_path.name}@{a / SR:.1f}s"))
        log.info("%s %4.1fs  %s\n      heard: %s", language, (b - a) / SR, text, hyp)
    return pieces


def variety_of(script_path: Path) -> str | None:
    """emirati, msa or english, from the script's "### n. ..." heading."""
    for line in script_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("###"):
            for key, variety in (("English", "english"), ("Modern Standard", "msa"), ("MSA", "msa"),
                                 ("Emirati", "emirati")):
                if key in line:
                    return variety
    return None


def recorded_passages(folder: Path, varieties: set[str]) -> list[tuple[str, Path, Path]]:
    """(language, audio, script) for every recording/N.wav with a script/N.txt of a wanted variety."""
    out = []
    for audio in sorted((folder / "recording").glob("*.wav"), key=lambda p: (len(p.stem), p.stem)):
        script = folder / "script" / f"{audio.stem}.txt"
        if script.exists() and (variety := variety_of(script)) in varieties:
            out.append(("en" if variety == "english" else "ar", audio, script))
    return out


def load_clips(language: str, folder: Path) -> list[Piece]:
    from ..audio.sources import decode_to_pcm

    audio_ext = {".wav", ".m4a", ".mp3", ".flac", ".ogg", ".webm"}
    clips = sorted(p for p in folder.iterdir() if p.suffix.lower() in audio_ext)
    lines = [s.strip() for s in (folder / "script.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    if not clips:
        return []
    if len(clips) != len(lines):
        raise SystemExit(f"{folder}: {len(clips)} recordings but {len(lines)} lines in script.txt")
    return [Piece(language, decode_to_pcm(c), t, c.name) for c, t in zip(clips, lines, strict=True)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", type=Path, action="append", default=[],
                    help="a folder with recording/N.wav and script/N.txt (scripts/split_voiceover_script.py)")
    ap.add_argument("--varieties", default="msa,english",
                    help="which --recordings scripts to train on: any of emirati, msa, english")
    ap.add_argument("--passage", nargs=3, action="append", default=[], metavar=("LANG", "AUDIO", "SCRIPT"))
    ap.add_argument("--clips", nargs=2, action="append", default=[], metavar=("LANG", "FOLDER"))
    ap.add_argument("--reference", nargs=2, action="append", default=[], metavar=("LANG", "WAV"), required=True)
    ap.add_argument("--output", type=Path, default=Path("models/chatterbox-me"))
    # With ~1 min per language, validation loss bottoms out near step 50 and memorising starts
    # by 100; with 30+ min per language, raise both.
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--save-at", default="25,50,75,100")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--exaggeration", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import soundfile as sf
    import torch
    import torch.nn.functional as F
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS, punc_norm

    from ..asr.whisper_backend import load_asr, unload_all
    from ..tts.voice_adapter import add_lora, save_adapter

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    references = {lang: Path(p) for lang, p in args.reference}

    passages = [(lang, Path(a), Path(s)) for lang, a, s in args.passage]
    for folder in args.recordings:
        passages += recorded_passages(folder, set(args.varieties.split(",")))
    asr = load_asr()
    pieces = [p for lang, a, s in passages for p in load_passage(lang, a, s, asr)]
    pieces += [p for lang, f in args.clips if Path(f).is_dir() for p in load_clips(lang, Path(f))]
    unload_all()
    del asr
    languages = sorted({p.language for p in pieces})
    if missing := [lang for lang in languages if lang not in references]:
        raise SystemExit(f"no --reference for {missing}")

    tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    t3, tokenizer, s3_tokzr = tts.t3, tts.tokenizer, tts.s3gen.tokenizer
    hp = t3.hp

    conds = {}
    for lang in languages:
        tts.prepare_conditionals(str(references[lang]), exaggeration=args.exaggeration)
        conds[lang] = tts.conds

    def encode(piece: Piece) -> dict:
        text = tokenizer.text_to_tokens(punc_norm(piece.text), language_id=piece.language).to("cuda")
        text = F.pad(F.pad(text, (1, 0), value=hp.start_text_token), (0, 1), value=hp.stop_text_token)
        with torch.no_grad():
            speech, _ = s3_tokzr.forward([piece.audio])
        speech = torch.atleast_2d(speech).to("cuda").long()
        speech = F.pad(F.pad(speech, (1, 0), value=hp.start_speech_token), (0, 1), value=hp.stop_speech_token)
        return {"lang": piece.language, "text": text.long(), "speech": speech}

    encoded = [encode(p) for p in pieces]
    # hold out the last ~10% of each language's pieces (at least one)
    held: set[int] = set()
    for lang in languages:
        idx = [i for i, p in enumerate(pieces) if p.language == lang]
        held |= set(idx[-max(1, len(idx) // 10):])
    val = [encoded[i] for i in sorted(held)]
    train = [e for i, e in enumerate(encoded) if i not in held]
    seconds = {lang: sum(len(p.audio) for p in pieces if p.language == lang) / SR for lang in languages}
    log.info("pieces: %d train, %d held out; audio per language: %s", len(train), len(val),
             {k: f"{v:.0f}s" for k, v in seconds.items()})

    def loss_of(ex) -> torch.Tensor:
        from chatterbox.models.t3.modules.cond_enc import T3Cond

        c = conds[ex["lang"]].t3
        # A fresh T3Cond each step: prepare_conditioning caches embeddings on the object.
        cond = T3Cond(speaker_emb=c.speaker_emb, cond_prompt_speech_tokens=c.cond_prompt_speech_tokens,
                      emotion_adv=c.emotion_adv)
        text, speech = ex["text"], ex["speech"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = t3.forward(t3_cond=cond, text_tokens=text, text_token_lens=torch.tensor([text.size(1)]),
                             speech_tokens=speech, speech_token_lens=torch.tensor([speech.size(1)]), training=True)
        # next-token prediction: position t predicts speech token t+1, ending with the stop token
        logits = out.speech_logits[0, :-1].float()
        return F.cross_entropy(logits, speech[0, 1:])

    def val_loss() -> float:
        t3.eval()
        with torch.no_grad():
            v = float(np.mean([loss_of(e).item() for e in val]))
        t3.train()
        return v

    params = add_lora(t3.tfmr, rank=args.rank, alpha=args.alpha)
    trainable = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    warmup = max(1, args.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    save_at = {int(s) for s in args.save_at.split(",")}

    def render(step_dir: Path) -> list[dict]:
        t3.eval()
        rows = []
        for lang in languages:
            tts.conds = conds[lang]
            torch.manual_seed(0)
            with torch.inference_mode():
                wav = tts.generate(TEST_TEXT[lang], language_id=lang, exaggeration=args.exaggeration)
            path = step_dir / f"test-{lang}.wav"
            sf.write(path, wav.squeeze().float().cpu().numpy(), tts.sr)
            rows.append({"language": lang, "file": str(path)})
        t3.train()
        return rows

    history = [{"step": 0, "val_loss": val_loss()}]
    log.info("step 0: validation loss %.3f (base model)", history[0]["val_loss"])
    base_dir = args.output / "step-0-base"
    base_dir.mkdir(parents=True, exist_ok=True)
    render(base_dir)

    t3.train()
    order: list[dict] = []
    running, started = [], time.perf_counter()
    for step in range(1, args.steps + 1):
        if not order:
            order = random.sample(train, len(train))
        loss = loss_of(order.pop())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        running.append(loss.item())
        if step % 25 == 0 or step in save_at:
            v = val_loss()
            history.append({"step": step, "train_loss": float(np.mean(running)), "val_loss": v})
            log.info("step %d: train loss %.3f, validation loss %.3f", step, np.mean(running), v)
            running = []
        if step in save_at:
            step_dir = args.output / f"step-{step}"
            save_adapter(t3.tfmr, step_dir, {
                "base_model": "ResembleAI/chatterbox (multilingual, t3_mtl23ls_v2)",
                "step": step, "languages": languages,
                "references": {k: str(v) for k, v in references.items()},
                "audio_seconds": seconds, "train_pieces": len(train), "held_out_pieces": len(val),
                "rank": args.rank, "alpha": args.alpha, "learning_rate": args.lr,
                "exaggeration": args.exaggeration, "trainable_parameters": trainable, "seed": args.seed,
                "history": history,
                "pieces": [{"language": p.language, "source": p.source, "seconds": round(len(p.audio) / SR, 1),
                            "text": p.text, "held_out": i in held} for i, p in enumerate(pieces)],
            })
            render(step_dir)
            log.info("saved %s", step_dir)
    log.info("trained %d steps in %.0f s, peak GPU %.1f GB", args.steps, time.perf_counter() - started,
             torch.cuda.max_memory_allocated() / 1e9)
    (args.output / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
