"""Streaming transcription with a local-agreement stability rule.

Whisper is an offline model: it wants a window of audio and will rewrite its own
output when more arrives. Captions must not flicker, so something has to decide
when text is settled. A time boundary cannot do it — re-decoding the same audio
produces segments whose boundaries move, so "ends before now minus N seconds" both
re-emits text already shown and never settles a segment that reaches the end of
the buffer.

What is used instead is **local agreement** (LocalAgreement-2): the buffer of
uncommitted audio is re-decoded each tick, and the longest prefix on which two
consecutive decodes agree, word for word, is treated as stable. Agreement across
decodes is the evidence that more audio will not change the text. The agreed
prefix is committed, removed from the buffer, and cannot be revised; the rest is
shown as a provisional caption.

Consequences worth knowing:

* Committing costs one extra tick by construction, since agreement needs two
  decodes. That delay is part of what a participant waits for, so it is inside the
  measured latency rather than excluded from it.
* Words are accumulated into sentences before being emitted, because a caption
  that appears a word at a time is unreadable.
* `commit_seconds` survives only as a safety net: if two decodes keep disagreeing
  and the buffer fills, words older than that boundary are committed anyway, so
  the stream always makes progress.

Each committed segment stamps `first_audio_at` — the wall clock when the audio at
its end arrived — so the proposal's "time from utterance completion to a stable
caption" (§4) is measured, not estimated.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np

from ..config import settings
from ..types import TranscriptSegment, _uid
from ..utils import detect_language, normalise_whitespace
from .whisper_backend import WhisperASR, load_asr

log = logging.getLogger(__name__)

_SENTENCE_END = (".", "!", "?", "؟", "۔", "…", ":")


def _collapse_loops(text: str, max_phrase: int = 4, threshold: int = 3) -> str:
    """Collapse a phrase repeated back to back into a single occurrence.

    Whisper loops on unclear audio, emitting the same short phrase many times
    ("الوصول على الوصول على …"). Language-agnostic by construction, because the
    whole-segment repetition check misses a loop embedded in otherwise good
    speech — and a loop that reaches the transcript gets indexed and can end up
    cited as evidence.
    """
    words = text.split()
    if len(words) < threshold:
        return text

    out: list[str] = []
    i = 0
    while i < len(words):
        collapsed = False
        # Longest phrase first, so "a b a b a b" collapses to "a b", not "a".
        for size in range(min(max_phrase, (len(words) - i) // threshold), 0, -1):
            phrase = words[i : i + size]
            repeats = 1
            j = i + size
            while words[j : j + size] == phrase:
                repeats += 1
                j += size
            if repeats >= threshold:
                out.extend(phrase)
                i = j
                collapsed = True
                break
        if not collapsed:
            out.append(words[i])
            i += 1
    return " ".join(out)


@dataclass
class Word:
    """One decoded word, in absolute meeting time."""

    text: str
    start: float
    end: float
    probability: float | None = None

    @property
    def key(self) -> str:
        """Comparison form for agreement.

        Punctuation and case move between decodes while the word does not, so
        agreement is judged on the bare word.
        """
        return self.text.strip().strip(".,!?؟،۔:;\"'()[]").lower()


@dataclass
class CaptionUpdate:
    """One tick of output: what is settled, and what is still moving."""

    final: list[TranscriptSegment] = field(default_factory=list)
    partial: str = ""
    partial_start: float = 0.0
    audio_time: float = 0.0
    """Position in the meeting's audio timeline, in seconds."""


@dataclass
class LatencySample:
    audio_end: float
    committed_at: float
    latency: float
    chars: int


class StreamingTranscriber:
    """Drive an AudioSource through Whisper and emit CaptionUpdates."""

    def __init__(
        self,
        asr: WhisperASR | None = None,
        on_update: Callable[[CaptionUpdate], None] | None = None,
    ) -> None:
        self.asr = asr or load_asr()
        self.on_update = on_update
        self.terms: str | None = None
        """Meeting vocabulary (asr/terms.py), used when asr_term_prompt is on."""

        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_start = 0.0
        """Audio-timeline position of buffer[0]."""
        self._committed_upto = 0.0
        """Audio-timeline position of the last committed word's end.

        Deliberately separate from `_buffer_start`: the buffer keeps some already
        committed audio so Whisper still hears each word's onset, while this
        frontier is what stops that audio being transcribed a second time. Cutting
        the buffer at the frontier instead — as an earlier version did — clipped
        word onsets and made Whisper splice fragments into neighbouring words.
        """
        self._audio_time = 0.0
        self._last_frame_at = time.monotonic()

        self._prev_words: list[Word] = []
        """Previous tick's decode of the buffer, for the agreement comparison."""
        self._sentence: list[Word] = []
        """Agreed words not yet emitted as a segment."""

        self.segments: list[TranscriptSegment] = []
        self.latencies: list[LatencySample] = []
        self._partial = ""
        self._stop = threading.Event()
        self._lock = threading.RLock()

        mode = settings.streaming_mode
        if mode == "auto":
            mode = "utterance" if self.asr.backend in ("transformers", "cohere") else "agreement"
        self.mode = mode
        self.partials = True
        """Utterance mode only: decode provisional captions while speech runs on.
        Offline evaluation turns this off; it changes latency, not the transcript."""
        self._trailing_silence = 0.0
        self._utterance_has_speech = False
        self._voiced_seconds = 0.0
        """Voiced audio in the current utterance. One loud 100 ms frame (a cough,
        a click) must not be enough to send near-silence to Whisper, which then
        invents text such as "you" or "Thank you.\""""
        self._recent_rms: deque[float] = deque(maxlen=100)
        """Last ~10 s of 100 ms frame energies, for the room's noise floor."""

    # ---------------- properties ----------------

    @property
    def sample_rate(self) -> int:
        return settings.sample_rate

    @property
    def transcript_text(self) -> str:
        return " ".join(s.text for s in self.segments).strip()

    def stop(self) -> None:
        self._stop.set()

    # ---------------- main loop ----------------

    def run(self, source) -> Iterator[CaptionUpdate]:  # noqa: ANN001
        """Consume the source until it ends or stop() is called."""
        self.asr.load()
        if self.mode == "utterance":
            yield from self._run_utterances(source)
            return

        for block in source.frames():
            if self._stop.is_set():
                break
            if block.size == 0:
                continue

            with self._lock:
                self._buffer = np.concatenate([self._buffer, block])
                self._audio_time += len(block) / self.sample_rate
                self._last_frame_at = time.monotonic()
                buffer = self._buffer.copy()

            if not self._has_speech(buffer):
                # Silence settles whatever is provisional: no later audio can
                # revise words that are already followed by a pause.
                update = self._settle(reason="silence")
                if update:
                    yield self._notify(update)
                continue

            update = self._decode_tick(buffer)
            if update:
                yield self._notify(update)

        final = self._settle(reason="end")
        if final:
            yield self._notify(final)

    # ---------------- utterance mode ----------------

    def _run_utterances(self, source) -> Iterator[CaptionUpdate]:  # noqa: ANN001
        """Decode each complete utterance once, when the speaker pauses.

        Without word timings, sliding-window agreement degrades to whole-segment
        agreement, which rarely holds, so text was force-committed mid-phrase and
        repeated at window edges. Whisper is also more accurate on a whole phrase
        than on a fragment. Provisional captions are still decoded while speech
        continues, but never committed.
        """
        frame = int(0.1 * self.sample_rate)
        for block in source.frames():
            if self._stop.is_set():
                break
            if block.size == 0:
                continue
            with self._lock:
                self._buffer = np.concatenate([self._buffer, block])
                self._audio_time += len(block) / self.sample_rate
                self._last_frame_at = time.monotonic()

            for i in range(0, len(block), frame):
                chunk = block[i : i + frame]
                rms = float(np.sqrt(np.mean(np.square(chunk))))
                self._recent_rms.append(rms)
                if rms >= self._speech_threshold():
                    self._utterance_has_speech = True
                    self._trailing_silence = 0.0
                    self._voiced_seconds += len(chunk) / self.sample_rate
                else:
                    self._trailing_silence += len(chunk) / self.sample_rate

            if not self._utterance_has_speech:
                self._drop_leading(keep_seconds=0.3)  # pre-roll for the next onset
                continue
            if self._trailing_silence >= settings.utterance_pause_seconds:
                update = self._finish_utterance(len(self._buffer))
            elif self._buffer_seconds() >= settings.utterance_max_seconds:
                update = self._finish_utterance(self._quietest_cut())
            elif self.partials and self._voiced_seconds >= settings.min_speech_seconds:
                update = self._provisional()
            else:
                update = None
            if update:
                yield self._notify(update)

        if self._utterance_has_speech:
            update = self._finish_utterance(len(self._buffer))
            if update:
                yield self._notify(update)

    def _speech_threshold(self) -> float:
        """Speech energy threshold, raised above a noisy room's floor.

        A fixed threshold under a fan or air conditioner's hum sees every frame as
        speech, so no pause ever ends the utterance and captions wait for
        utterance_max_seconds. The floor is the quiet end of the last ~10 s; the
        cap keeps a long unbroken speaker from raising it above speech itself.
        """
        if not self._recent_rms:
            return settings.vad_energy_threshold
        floor = float(np.percentile(self._recent_rms, 10))
        return max(settings.vad_energy_threshold, min(settings.vad_noise_multiplier * floor, settings.vad_max_threshold))

    def _drop_leading(self, keep_seconds: float) -> None:
        with self._lock:
            excess = len(self._buffer) - int(keep_seconds * self.sample_rate)
            if excess > 0:
                self._buffer = self._buffer[excess:]
                self._buffer_start += excess / self.sample_rate

    def _quietest_cut(self) -> int:
        """Sample index of the lowest-energy 200 ms in the second half of the buffer."""
        win = int(0.2 * self.sample_rate)
        half = len(self._buffer) // 2
        best, best_rms = len(self._buffer), float("inf")
        for i in range(half, len(self._buffer) - win, win // 2):
            rms = float(np.sqrt(np.mean(np.square(self._buffer[i : i + win]))))
            if rms < best_rms:
                best, best_rms = i + win // 2, rms
        return best

    def _provisional(self) -> CaptionUpdate | None:
        with self._lock:
            buffer, audio_time, start = self._buffer.copy(), self._audio_time, self._buffer_start
        result = self.asr.transcribe(buffer, initial_prompt=self._utterance_prompt())
        text = normalise_whitespace(" ".join(
            (s.get("text") or "").strip() for s in result.segments if not self._is_hallucination(s)))
        if text == self._partial:
            return None
        self._partial = text
        return CaptionUpdate(final=[], partial=text, partial_start=start, audio_time=audio_time)

    def _finish_utterance(self, cut: int) -> CaptionUpdate | None:
        """Decode buffer[:cut] once, commit it, and keep the remainder."""
        with self._lock:
            audio = self._buffer[:cut].copy()
            start = self._buffer_start
            audio_time = self._audio_time
            self._buffer = self._buffer[cut:]
            self._buffer_start += cut / self.sample_rate
        voiced = self._voiced_seconds
        self._utterance_has_speech = False
        self._trailing_silence = 0.0
        self._voiced_seconds = 0.0
        if len(self._buffer):
            tail = self._buffer[-int(0.1 * self.sample_rate):]
            self._utterance_has_speech = float(np.sqrt(np.mean(np.square(tail)))) >= self._speech_threshold()

        if voiced < settings.min_speech_seconds:
            # Too little speech to be an utterance: drop it rather than decode.
            if self._partial:
                self._partial = ""
                return CaptionUpdate(final=[], partial="", audio_time=audio_time)
            return None

        result = self.asr.transcribe(audio, initial_prompt=self._utterance_prompt())
        text = normalise_whitespace(" ".join(
            (s.get("text") or "").strip() for s in result.segments if not self._is_hallucination(s)))
        self._partial = ""
        finals = [seg for seg in (self._make_segment(words) for words in
                                  self._sentences(text, start, start + len(audio) / self.sample_rate)) if seg]
        return CaptionUpdate(final=finals, partial="", audio_time=audio_time)

    @staticmethod
    def _sentences(text: str, start: float, end: float) -> list[list[Word]]:
        """Split an utterance at sentence ends; times are shared by character share."""
        if not text:
            return []
        parts, current = [], []
        for token in text.split():
            current.append(token)
            if token.endswith(_SENTENCE_END):
                parts.append(" ".join(current))
                current = []
        if current:
            parts.append(" ".join(current))
        total = sum(len(p) for p in parts) or 1
        out, t = [], start
        for p in parts:
            t_end = t + (end - start) * len(p) / total
            out.append([Word(text=" " + p, start=t, end=t_end)])
            t = t_end
        return out

    def _notify(self, update: CaptionUpdate) -> CaptionUpdate:
        if self.on_update:
            try:
                self.on_update(update)
            except Exception:
                log.exception("caption callback failed")
        return update

    # ---------------- speech gate ----------------

    def _has_speech(self, audio: np.ndarray) -> bool:
        """RMS gate over the most recent second.

        On a meeting stream most ticks are silence. Decoding them spends the
        latency budget for nothing and invites Whisper's hallucinations-on-silence.
        """
        if audio.size < int(settings.min_speech_seconds * self.sample_rate):
            return False
        tail = audio[-self.sample_rate :]
        rms = float(np.sqrt(np.mean(np.square(tail))))
        return rms >= settings.vad_energy_threshold

    # ---------------- decoding ----------------

    def _context_prompt(self) -> str | None:
        """Feed the tail of settled text back as decoding context.

        Keeps terminology and proper nouns stable across buffer boundaries. It
        cuts both ways in a bilingual meeting — an English prompt biases the
        decoder toward English — so it is switchable
        (`FULL_SIGHT_ASR_CONTEXT_PROMPT=false`) and is a useful ablation.
        """
        terms = self.terms if settings.asr_term_prompt else None
        tail = ""
        if settings.asr_context_prompt and self.segments:
            tail = " ".join(s.text for s in self.segments[-2:]).strip()
        if not terms:
            return tail[-200:] or None
        # Vocabulary first, then the most recent speech: Whisper weighs the end
        # of its prompt most, and continuity matters more than any single term.
        return f"{terms}. {tail[-100:]}".strip() if tail else terms

    def _utterance_prompt(self) -> str | None:
        """Utterance mode decoded without a prompt before term prompting existed;
        it stays that way unless the experiment is switched on."""
        return self._context_prompt() if settings.asr_term_prompt else None

    def _decode_tick(self, buffer: np.ndarray) -> CaptionUpdate | None:
        with self._lock:
            buffer_start = self._buffer_start
            audio_time = self._audio_time

        result = self.asr.transcribe(buffer, initial_prompt=self._context_prompt())
        # Drop what is already committed. Judged on each word's midpoint, because
        # Whisper's word boundaries jitter by tens of milliseconds between decodes
        # and an end-time test would let a word through twice.
        words = [
            w for w in self._words_from(result, buffer_start)
            if (w.start + w.end) / 2.0 > self._committed_upto
        ]
        if not words:
            self._prev_words = []
            return None

        # --- the agreement step ---
        agreed_count = self._common_prefix(self._prev_words, words)
        agreed = words[:agreed_count]
        rest = words[agreed_count:]

        buffer_full = self._buffer_seconds() >= settings.window_seconds

        # Safety net: if two decodes keep disagreeing the buffer would grow
        # without limit, so words that are old enough are committed regardless.
        if not agreed and buffer_full:
            boundary = audio_time - settings.commit_seconds
            forced = [w for w in words if w.end <= boundary]
            if forced:
                log.debug("forcing %d words past the agreement rule", len(forced))
                agreed, rest = forced, words[len(forced) :]

        self._prev_words = rest

        finals: list[TranscriptSegment] = []
        if agreed:
            self._sentence.extend(agreed)
            self._committed_upto = max(self._committed_upto, agreed[-1].end)
            # Force a segment out when the buffer is full, so trimming has a
            # boundary to cut at and the stream keeps moving.
            finals = self._emit_sentences(force=buffer_full)

        self._trim_buffer()
        self._partial = normalise_whitespace("".join(w.text for w in rest))
        if not finals and not self._partial:
            return None
        return CaptionUpdate(
            final=finals,
            partial=self._partial,
            partial_start=rest[0].start if rest else audio_time,
            audio_time=audio_time,
        )

    def _words_from(self, result, buffer_start: float) -> list[Word]:  # noqa: ANN001
        """Flatten the decode into absolute-time words.

        Falls back to treating a whole segment as one 'word' when the backend
        gives no word timings — the transformers path does not, so the agreement
        rule then operates at segment granularity rather than failing.
        """
        words: list[Word] = []
        for seg in result.segments:
            if self._is_hallucination(seg):
                continue
            seg_words = seg.get("words")
            if seg_words:
                for w in seg_words:
                    text = w.get("word") or ""
                    if not text.strip():
                        continue
                    words.append(Word(
                        text=text,
                        start=buffer_start + float(w.get("start", 0.0)),
                        end=buffer_start + float(w.get("end", 0.0)),
                        probability=w.get("probability"),
                    ))
            else:
                text = (seg.get("text") or "").strip()
                if text:
                    words.append(Word(
                        text=" " + text,
                        start=buffer_start + float(seg.get("start", 0.0)),
                        end=buffer_start + float(seg.get("end", 0.0)),
                        probability=seg.get("avg_logprob"),
                    ))
        return words

    @staticmethod
    def _common_prefix(previous: list[Word], current: list[Word]) -> int:
        """How many leading words two consecutive decodes agree on."""
        n = 0
        for a, b in zip(previous, current, strict=False):
            if not a.key or a.key != b.key:
                break
            n += 1
        return n

    # ---------------- buffer bookkeeping ----------------

    def _buffer_seconds(self) -> float:
        with self._lock:
            return len(self._buffer) / self.sample_rate

    def _trim_buffer(self) -> None:
        """Release audio that is neither uncommitted nor useful as context.

        A margin of already committed audio is kept (`asr_context_seconds`) so the
        next decode hears the onset of the first uncommitted word. The hard cap at
        `window_seconds` bounds decode cost; the force-commit above runs first, so
        the cap never discards audio whose words have not been committed.
        """
        with self._lock:
            keep_from = self._committed_upto - settings.asr_context_seconds
            max_samples = int(settings.window_seconds * self.sample_rate)
            if len(self._buffer) > max_samples:
                overflow = (len(self._buffer) - max_samples) / self.sample_rate
                keep_from = max(keep_from, self._buffer_start + overflow)

            drop_seconds = keep_from - self._buffer_start
            if drop_seconds <= 0:
                return
            drop = min(int(drop_seconds * self.sample_rate), len(self._buffer))
            self._buffer = self._buffer[drop:]
            self._buffer_start += drop / self.sample_rate

    # ---------------- segment assembly ----------------

    def _emit_sentences(self, force: bool = False) -> list[TranscriptSegment]:
        """Turn agreed words into readable segments.

        Breaks on sentence-final punctuation, or on length when a speaker runs on
        without it — a caption line has to stay readable either way.
        """
        out: list[TranscriptSegment] = []
        while self._sentence:
            cut = None
            for i, w in enumerate(self._sentence):
                if w.text.strip().endswith(_SENTENCE_END):
                    cut = i + 1
                    break
            span = self._sentence[-1].end - self._sentence[0].start
            too_long = (
                span >= settings.max_segment_seconds
                or sum(len(w.text) for w in self._sentence) >= 220
            )
            if cut is None:
                if not (force or too_long):
                    break
                cut = len(self._sentence)

            chunk, self._sentence = self._sentence[:cut], self._sentence[cut:]
            segment = self._make_segment(chunk)
            if segment:
                out.append(segment)
        return out

    def _make_segment(self, words: list[Word]) -> TranscriptSegment | None:
        text = self._strip_hallucinated_spans(
            normalise_whitespace("".join(w.text for w in words))
        )
        if not text:
            return None

        with self._lock:
            audio_time = self._audio_time
            frame_at = self._last_frame_at

        end = words[-1].end
        probs = [w.probability for w in words if w.probability is not None]
        segment = TranscriptSegment(
            id=_uid("seg"),
            start=words[0].start,
            end=end,
            text=text,
            language=detect_language(text),
            is_final=True,
            asr_condition=self.asr.condition,
            avg_logprob=float(np.mean(probs)) if probs else None,
            # Wall clock when this segment's final audio arrived.
            first_audio_at=frame_at - max(0.0, audio_time - end),
        )
        self.segments.append(segment)

        now = time.monotonic()
        self.latencies.append(LatencySample(
            audio_end=end,
            committed_at=now,
            latency=max(0.0, now - segment.first_audio_at),
            chars=len(text),
        ))
        return segment

    def _settle(self, reason: str) -> CaptionUpdate | None:
        """Commit everything provisional. Used at a pause and at the end.

        A pause means no later audio can revise the words before it, so the
        agreement rule has nothing left to wait for.
        """
        with self._lock:
            audio_time = self._audio_time

        pending = self._prev_words
        if pending:
            self._sentence.extend(pending)
            self._committed_upto = max(self._committed_upto, pending[-1].end)
            self._prev_words = []
            self._trim_buffer()

        if not self._sentence:
            if self._partial:
                self._partial = ""
                return CaptionUpdate(final=[], partial="", audio_time=audio_time)
            return None

        finals = self._emit_sentences(force=True)
        self._partial = ""
        log.debug("settled %d segment(s) on %s", len(finals), reason)
        if not finals:
            return None
        return CaptionUpdate(final=finals, partial="", audio_time=audio_time)

    # ---------------- hallucination filter ----------------

    _HALLUCINATIONS = {
        "you", "thank you", "thanks for watching", "subtitles by", "ترجمة",
        "شكرا لكم على المشاهدة", "please subscribe", "subscribe",
        "thanks for listening", "الترجمة", "ترجمة نانسي قنقر",
        "اشتركوا في القناة", "لا تنسى الاشتراك في القناة", "شكرا للمشاهدة",
        # Cohere Transcribe labels music-only audio rather than staying silent.
        "موسيقى", "music",
    }

    _HALLUCINATION_SPANS = (
        # Subtitle boilerplate Whisper splices *inside* otherwise good speech, so
        # a whole-segment match never catches it.
        "اشتركوا في القناة", "اشتركوا في", "لا تنسى الاشتراك",
        "subscribe to the channel", "thanks for watching",
    )

    def _strip_hallucinated_spans(self, text: str) -> str:
        for span in self._HALLUCINATION_SPANS:
            if span in text:
                text = text.replace(span, " ")
        return normalise_whitespace(_collapse_loops(text))

    def _is_hallucination(self, seg: dict) -> bool:
        """Reject Whisper's silence artefacts before they reach the transcript.

        Whisper emits training-set boilerplate ("thank you for watching",
        subtitle credits) over near-silence. Left in, these are committed,
        indexed, and become citable evidence in an answer — so they are dropped at
        the decode, not downstream.
        """
        text = (seg.get("text") or "").strip()
        if not text:
            return True
        low = text.lower().strip(" .!?،؟…")
        if not low or low in self._HALLUCINATIONS:
            return True
        if seg.get("no_speech_prob", 0.0) > 0.85 and len(low) < 25:
            return True
        lp = seg.get("avg_logprob")
        if lp is not None and lp < -1.4:
            return True
        # A couple of tokens repeated many times is a decoder loop, not speech.
        words = low.split()
        return len(words) >= 6 and len(set(words)) <= 2

    # ---------------- reporting ----------------

    def latency_stats(self) -> dict[str, float]:
        """Caption latency: median and tail, not just a mean (proposal §4)."""
        if not self.latencies:
            return {}
        xs = sorted(s.latency for s in self.latencies)
        return {
            "n": len(xs),
            "mean_s": round(sum(xs) / len(xs), 3),
            "median_s": round(xs[len(xs) // 2], 3),
            "p90_s": round(xs[min(len(xs) - 1, int(0.9 * len(xs)))], 3),
            "max_s": round(xs[-1], 3),
        }
