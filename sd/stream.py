"""Transcribe a long talking take in pieces while you are still talking.

On 8 Dec a 19 s take waited 7 s for Whisper after the key came up, and takes can now run
for minutes. While you talk, every pause after about 8 s hands the words so far to Whisper
in the background; letting go then only waits for the last few seconds. Each piece gets
the end of the text before it as its prompt, so a sentence cut at a breath still reads as
one sentence.
"""
import time

import numpy as np

from .voice import boost

RATE = 16000


def find_cut(audio, rate=RATE, window_s=0.3, quiet=0.2, floor=0.0015):
    """Where to cut: the middle of the quietest window_s stretch, if it is a real pause
    (under `quiet` x the loud level of this audio, or under `floor`). None if there is no
    pause, so words are never split mid-sound unless the caller forces it."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    i = quietest(audio, rate, window_s)
    if i is None:
        return None
    n = int(rate * 0.02)
    frames = audio[: audio.size // n * n].reshape(-1, n)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    loud = float(np.percentile(rms, 90))
    w = max(1, int(round(window_s / 0.02)))
    level = float(np.mean(rms[i // n - w // 2: i // n - w // 2 + w]))
    return i if level <= max(quiet * loud, floor) else None


def quietest(audio, rate=RATE, window_s=0.3):
    """Sample index at the middle of the quietest window_s stretch, or None if too short."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = int(rate * 0.02)
    w = max(1, int(round(window_s / 0.02)))
    if audio.size < n * (w + 1):
        return None
    frames = audio[: audio.size // n * n].reshape(-1, n)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    avg = np.convolve(rms, np.ones(w) / w, mode="valid")
    k = int(np.argmin(avg))
    return (k + w // 2) * n


class Streamer:
    """One talking take. poll() from the UI thread while recording; finish() on the worker.

    executor must run one task at a time (pieces are decoded in order, each prompted by the
    text before it)."""

    def __init__(self, whisper, words, executor, min_s=8.0, max_s=24.0):
        self.whisper = whisper
        self.words = list(words or [])
        self.executor = executor
        self.min_s = min_s
        self.max_s = max_s
        self.cut = 0  # 16 kHz samples already handed to Whisper
        self.futures = []
        self.texts = []
        self.stats = []
        self.closed = False

    def poll(self, mic):
        """Hand off the next piece if there is a pause after min_s (or force at max_s)."""
        if self.closed:
            return False
        n = mic.samples()
        pending = n - self.cut
        if pending < self.min_s * RATE:
            return False
        lo = self.cut + int(self.min_s * 0.6 * RATE)  # never cut a tiny piece
        seg = mic.slice(lo, n - int(0.1 * RATE))  # leave the newest 100 ms: a word may be starting
        k = find_cut(seg)
        if k is None:
            if pending < self.max_s * RATE:
                return False
            k = quietest(seg)  # long run with no clear pause: cut at its softest point
            if k is None:
                return False
        end = lo + k
        piece = mic.slice(self.cut, end)
        self.cut = end
        self.futures.append(self.executor.submit(self._decode, piece))
        return True

    def _decode(self, piece):
        audio, gain = boost(piece)
        text, st = self.whisper.transcribe(audio, self.words, prior=" ".join(self.texts))
        st = dict(st, seconds=round(piece.size / RATE, 2))
        if gain != 1.0:
            st["gain"] = gain
        self.texts.append(text)
        self.stats.append(st)
        return text

    def finish(self, tail):
        """Decode what is left after the last cut, wait for every piece, join them.
        Returns (text, stats) shaped like Whisper.transcribe's, plus piece counts."""
        self.closed = True
        t = time.perf_counter()
        last = self.executor.submit(self._decode, np.asarray(tail, dtype=np.float32).reshape(-1))
        for f in self.futures:
            f.result()
        last.result()
        text = " ".join(x.strip() for x in self.texts if x and x.strip()).strip()
        toks = sum(s.get("tokens") or 0 for s in self.stats)

        def weighted(key):
            pairs = [(s[key], s.get("tokens") or 0) for s in self.stats if s.get(key) is not None]
            total = sum(n for _, n in pairs)
            return round(sum(v * n for v, n in pairs) / total, 3) if total else None

        maxes = [s.get("no_speech_max") for s in self.stats if s.get("no_speech_max") is not None]
        stats = {
            "whisper_ms": int((time.perf_counter() - t) * 1000),  # what letting go waited for
            "whisper_total_ms": sum(s.get("whisper_ms") or 0 for s in self.stats),
            "avg_logprob": weighted("avg_logprob"),
            "no_speech": weighted("no_speech"),
            "no_speech_max": round(max(maxes), 3) if maxes else None,
            "speech_seconds": round(sum(s.get("speech_seconds") or 0 for s in self.stats), 3),
            "tokens": toks,
            "pieces": len(self.stats),
        }
        return text, stats

    def discard(self):
        """Cancelled take: stop handing off pieces (one already decoding just finishes)."""
        self.closed = True
        for f in self.futures:
            f.cancel()
