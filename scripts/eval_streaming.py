"""Measure what the live caption path loses compared with clip-by-clip decoding.

Consecutive Mixat clips of each development episode are joined, in their
original order, into one continuous recording (real gaps up to 1.5 s are kept
as silence). The recording is replayed through the production
StreamingTranscriber, and the joined transcript is scored against the joined
references. The same model decoding each clip separately gives the offline
reference point, so the difference is the cost of live streaming.

Development episodes only: these decisions must not be tuned on the final test.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from full_sight.asr.streaming import StreamingTranscriber  # noqa: E402
from full_sight.asr.whisper_backend import WhisperASR  # noqa: E402
from full_sight.config import settings  # noqa: E402
from full_sight.eval.dataset import load_manifest  # noqa: E402
from full_sight.eval.metrics import cer, wer  # noqa: E402

DEV = ["ThinkWithHessa_1", "ThinkWithHessa_2", "ThinkWithHessa_3"]
MODELS = {
    "adapted": str(ROOT / "models/whisper-small-mixat"),
    "large-v3": "openai/whisper-large-v3",
    # The checkpoint .env currently runs live; this measures it on the live path.
    "turbo-adapted": str(ROOT / "models/whisper-large-v3-turbo-mixat-decoder-joined-clean"),
}
SR = 16000


class ArraySource:
    """Feeds a prepared array in 1-second blocks, as fast as decoding allows."""

    def __init__(self, audio: np.ndarray, block_seconds: float = 1.0) -> None:
        self.audio, self.block = audio, int(block_seconds * SR)

    def frames(self):
        for i in range(0, len(self.audio), self.block):
            yield self.audio[i : i + self.block]


def episode_audio(rows) -> tuple[np.ndarray, str]:
    # Filenames end in _<start_ms>_<end_ms>; order by start and keep short real gaps.
    rows = sorted(rows, key=lambda r: int(r.id.split("_")[-2]))
    parts, refs, prev_end = [], [], None
    for r in rows:
        start, end = (int(x) / 1000 for x in r.id.split("_")[-2:])
        if prev_end is not None:
            parts.append(np.zeros(int(min(max(start - prev_end, 0.2), 1.5) * SR), np.float32))
        parts.append(r.load_audio().astype(np.float32))
        refs.append(r.reference)
        prev_end = end
    return np.concatenate(parts), " ".join(refs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--mode", choices=["agreement", "utterance"], required=True)
    ap.add_argument("--episodes", nargs="*", default=DEV)
    ap.add_argument("--output", type=Path, default=ROOT / "data/experiments/dev/streaming.jsonl")
    args = ap.parse_args()

    rows = load_manifest(ROOT / "data/mixat/manifest.jsonl", split="test")
    asr = WhisperASR(MODELS[args.model], "transformers", condition=args.model)
    asr.load()
    settings.streaming_mode = args.mode
    for episode in args.episodes:
        audio, reference = episode_audio([r for r in rows if r.meeting == episode])
        tr = StreamingTranscriber(asr=asr)
        tr.partials = False  # provisional captions change latency, not the transcript
        started = time.monotonic()
        for _ in tr.run(ArraySource(audio)):
            pass
        hyp = " ".join(s.text for s in tr.segments)
        w = wer(reference, hyp)
        rec = {"model": args.model, "variant": args.mode, "episode": episode,
               "audio_seconds": len(audio) / SR, "seconds": time.monotonic() - started,
               "wer": w.rate, **w.to_dict(), "cer": cer(reference, hyp), "segments": len(tr.segments),
               "hypothesis": hyp}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{args.model}/{args.mode} {episode}: WER {w.rate:.2%} (S{w.substitutions} D{w.deletions} "
              f"I{w.insertions} / {w.reference_length}), CER {rec['cer']:.2%}, {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
