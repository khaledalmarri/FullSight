# Capturing meeting audio on macOS

## Why this needs setting up

macOS gives no API for capturing another application's output. Teams' audio is not
readable by a second process. The standard route is a **virtual audio driver**: set
it as Teams' output device, and it then appears as an *input* device that Full
Sight can read.

The proposal's arrangement is one authorized host supplying both their microphone
and the Teams output (§2), which is `MixedSource` — two inputs summed and halved.

## Options in order of effort

### 1. File replay — no setup

Record the meeting (Teams does this natively), then point Full Sight at the file.
`FileSource` decodes anything ffmpeg reads, `.mp4` recordings included.

```bash
python scripts/demo.py --audio ~/Downloads/meeting.mp4 --realtime
```

Fully reproducible, and the right mode for evaluation: `--realtime` for honest
latency numbers, without it for fast WER runs.

### 2. Microphone only — no setup

Captures the host's voice, not the remote participants. Useful for testing the
streaming path.

### 3. Loopback — one install

```bash
brew install blackhole-2ch
```

Then in **System Settings → Sound**, set BlackHole 2ch as the output device. Teams
audio now flows into it, and `LoopbackSource` finds it automatically by name.

The catch: with BlackHole as output you cannot hear the meeting. Fix it with a
Multi-Output Device in **Audio MIDI Setup** (`⌘Space` → "Audio MIDI Setup"):

1. `+` → *Create Multi-Output Device*
2. Check both **BlackHole 2ch** and your speakers or headphones
3. Set that Multi-Output Device as the system output

Audio now goes to both your ears and Full Sight.

### 4. Microphone + meeting audio — the full arrangement

Choose **Microphone + meeting audio** in the UI, or:

```python
from full_sight.audio.sources import open_source
source = open_source("mixed")          # autodetects the loopback device
```

`MixedSource` aligns frames by arrival, sums, and halves, so a two-source mix
cannot clip. A stalled source does not block the other; it drops a frame rather
than letting lag accumulate.

## Checking what the system sees

```bash
python -c "from full_sight.audio.sources import list_input_devices as l; \
           [print(d['index'], d['name']) for d in l()]"
```

The web UI shows the same list in its environment line. Pass `device=<index>` to
any device source to override autodetection.

## Before recording anyone

Participant consent, and the classification review the proposal flags (§5). The
prototype keeps documents and raw audio on the host device; only approved summary
text reaches the TTS service, and `FULL_SIGHT_TTS_BACKEND=say` removes even that.
