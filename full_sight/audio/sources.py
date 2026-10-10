"""Audio sources.

One protocol, several implementations. The streaming ASR layer only ever sees
`AudioSource`, so adding system-audio capture later changes nothing upstream.

  FileSource      replay a recording at real time  -> reproducible evaluation
  MicSource       the host's microphone            -> their own voice
  LoopbackSource  a virtual output device          -> what Teams plays back
  MixedSource     sum of the two above             -> the full meeting (§2)

Why loopback at all: macOS gives no API for capturing another app's output. The
standard route is a virtual driver (BlackHole) set as Teams' output, which then
appears as an *input* device we can read. See docs/AUDIO_SETUP.md.
"""

from __future__ import annotations

import contextlib
import queue
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from ..config import settings


@runtime_checkable
class AudioSource(Protocol):
    """Yields mono float32 frames in [-1, 1] at `settings.sample_rate`."""

    sample_rate: int

    def frames(self) -> Iterator[np.ndarray]: ...
    def close(self) -> None: ...


def _to_mono_float32(x: np.ndarray) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.dtype != np.float32:
        if np.issubdtype(x.dtype, np.integer):
            x = x.astype(np.float32) / float(np.iinfo(x.dtype).max)
        else:
            x = x.astype(np.float32)
    return np.clip(x, -1.0, 1.0)


def decode_to_pcm(path: str | Path, sample_rate: int | None = None) -> np.ndarray:
    """Decode any media file (wav, mp3, m4a, mp4 recording) to mono float32.

    Routed through ffmpeg so Teams .mp4 recordings work as an input with no
    special-casing.
    """
    sample_rate = sample_rate or settings.sample_rate
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
        "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed to decode {path}: {proc.stderr.decode('utf-8', 'replace')[:400]}"
        )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


# --------------------------------------------------------------------------- #

class FileSource:
    """Replay a recording. `realtime=False` runs as fast as possible.

    Keep realtime=True for latency measurements and False for WER runs, where
    wall-clock pacing only wastes time.
    """

    def __init__(
        self,
        path: str | Path,
        realtime: bool = True,
        chunk_seconds: float | None = None,
        sample_rate: int | None = None,
    ) -> None:
        self.sample_rate = sample_rate or settings.sample_rate
        self.path = Path(path)
        self.realtime = realtime
        self.chunk = int((chunk_seconds or settings.chunk_seconds) * self.sample_rate)
        self._pcm = decode_to_pcm(self.path, self.sample_rate)
        self._closed = False

    @property
    def duration(self) -> float:
        return len(self._pcm) / self.sample_rate

    def frames(self) -> Iterator[np.ndarray]:
        started = time.monotonic()
        for i in range(0, len(self._pcm), self.chunk):
            if self._closed:
                return
            block = self._pcm[i : i + self.chunk]
            if self.realtime:
                target = started + (i + len(block)) / self.sample_rate
                lag = target - time.monotonic()
                if lag > 0:
                    time.sleep(lag)
            yield block

    def close(self) -> None:
        self._closed = True


class _DeviceSource:
    """Shared base for live capture via sounddevice."""

    def __init__(self, device: int | str | None, sample_rate: int | None = None,
                 chunk_seconds: float | None = None) -> None:
        self.sample_rate = sample_rate or settings.sample_rate
        self.device = device
        self.chunk = int((chunk_seconds or settings.chunk_seconds) * self.sample_rate)
        self._q: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
        self._stream = None
        self._closed = False

    def _callback(self, indata, frames_, time_info, status) -> None:  # noqa: ANN001
        # Never raise here: PortAudio calls this on a realtime thread. A full
        # queue means drop the block rather than stall capture — a gap in the
        # audio beats a lag that keeps growing.
        with contextlib.suppress(queue.Full):
            self._q.put_nowait(_to_mono_float32(np.asarray(indata)))

    def frames(self) -> Iterator[np.ndarray]:
        import sounddevice as sd

        self._stream = sd.InputStream(
            samplerate=self.sample_rate, channels=1, dtype="float32",
            blocksize=self.chunk, device=self.device, callback=self._callback,
        )
        with self._stream:
            while not self._closed:
                try:
                    yield self._q.get(timeout=0.5)
                except queue.Empty:
                    continue

    def close(self) -> None:
        self._closed = True


class MicSource(_DeviceSource):
    """The host's microphone."""


class LoopbackSource(_DeviceSource):
    """A virtual output device (e.g. BlackHole 2ch) read as an input.

    With no device given, picks the first input whose name looks like a known
    loopback driver, so the common setup needs no configuration.
    """

    KNOWN = ("blackhole", "loopback", "soundflower", "aggregate", "multi-output")

    def __init__(self, device: int | str | None = None, **kw) -> None:
        if device is None:
            device = self._autodetect()
        super().__init__(device, **kw)

    @classmethod
    def _autodetect(cls) -> int | str | None:
        for dev in list_input_devices():
            if any(k in dev["name"].lower() for k in cls.KNOWN):
                return dev["index"]
        raise RuntimeError(
            "No loopback input device found. Install BlackHole "
            "(`brew install blackhole-2ch`) and set it as the meeting app's "
            "output, or pass device= explicitly. See docs/AUDIO_SETUP.md."
        )


class MixedSource:
    """Sum several sources into one stream.

    This is the host capture the proposal describes: their microphone *and* the
    meeting app's output audio (§2). Frames are aligned by arrival, then summed
    and halved; a source that stalls does not block the others.
    """

    def __init__(self, sources: list[AudioSource]) -> None:
        if not sources:
            raise ValueError("MixedSource needs at least one source")
        self.sources = sources
        self.sample_rate = sources[0].sample_rate
        self.chunk = int(settings.chunk_seconds * self.sample_rate)
        self._q: queue.Queue[tuple[int, np.ndarray]] = queue.Queue(maxsize=256)
        self._threads: list[threading.Thread] = []
        self._closed = False

    def _pump(self, idx: int, src: AudioSource) -> None:
        for block in src.frames():
            if self._closed:
                return
            # A stalled consumer must not block the other source's pump.
            with contextlib.suppress(queue.Full):
                self._q.put((idx, block), timeout=1.0)

    def frames(self) -> Iterator[np.ndarray]:
        for i, s in enumerate(self.sources):
            t = threading.Thread(target=self._pump, args=(i, s), daemon=True)
            t.start()
            self._threads.append(t)

        pending: dict[int, np.ndarray] = {}
        while not self._closed:
            try:
                idx, block = self._q.get(timeout=0.5)
            except queue.Empty:
                if not any(t.is_alive() for t in self._threads):
                    return
                continue
            prev = pending.get(idx)
            pending[idx] = block if prev is None else np.concatenate([prev, block])

            ready = min((len(v) for v in pending.values()), default=0)
            if len(pending) < len(self.sources) or ready < self.chunk:
                continue
            n = ready - (ready % self.chunk)
            mix = np.zeros(n, dtype=np.float32)
            for k, v in pending.items():
                mix += v[:n]
                pending[k] = v[n:]
            yield np.clip(mix / len(self.sources), -1.0, 1.0)

    def close(self) -> None:
        self._closed = True
        for s in self.sources:
            s.close()


# --------------------------------------------------------------------------- #

def list_input_devices() -> list[dict]:
    """Every capture device, so the host UI can offer a real choice."""
    try:
        import sounddevice as sd
    except Exception:
        return []
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d.get("max_input_channels", 0) > 0:
            out.append({
                "index": i,
                "name": d["name"],
                "channels": d["max_input_channels"],
                "default_samplerate": d.get("default_samplerate"),
            })
    return out


def open_source(kind: str, **kw) -> AudioSource:
    """Factory used by the web layer. `kind` is one of the source names."""
    kind = kind.lower()
    if kind == "file":
        return FileSource(kw.pop("path"), **kw)
    if kind == "mic":
        return MicSource(kw.pop("device", None), **kw)
    if kind == "loopback":
        return LoopbackSource(kw.pop("device", None), **kw)
    if kind == "mixed":
        mic = MicSource(kw.pop("mic_device", None))
        loop = LoopbackSource(kw.pop("loopback_device", None))
        return MixedSource([mic, loop])
    raise ValueError(f"unknown audio source: {kind!r}")
