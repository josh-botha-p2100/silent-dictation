"""Voice: how much speech and noise the mic heard, and Whisper speech-to-text.

The engine settings come from earlier dictation testing: one greedy pass rather
than beams (the beams were over half the time and changed nothing on the measured sentence),
and your custom words passed to Whisper as its prompt (it took a test set from 94 to 99 words right of
100 on the test phrases), with a spelling pass afterwards because the prompt alone is not
trusted.
"""
import os
import time

import numpy as np

from .config import ROOT

RATE = 16000


def analyse(audio, rate=RATE):
    """Speech share, loudness and signal-to-noise of a recording, from 20 ms frames."""
    n = int(rate * 0.02)
    if audio.size < n * 5:
        return {"seconds": audio.size / rate, "speech": 0.0, "snr_db": 0.0, "peak": 0.0, "voiced": False}
    frames = audio[: audio.size // n * n].reshape(-1, n)
    rms = np.sqrt(np.mean(frames * frames, axis=1)) + 1e-9
    floor = float(np.percentile(rms, 15))
    peak = float(np.percentile(rms, 95))
    speech = float(np.mean(rms > max(floor * 3.5, 0.006)))
    snr_db = float(20 * np.log10(peak / floor))
    voiced = speech >= 0.10 and peak >= 0.012
    return {"seconds": round(audio.size / rate, 2), "speech": round(speech, 2), "snr_db": round(snr_db, 1),
            "peak": round(peak, 4), "floor": round(floor, 5), "voiced": bool(voiced)}


def lip_sync(mouth_track, audio, t0, rate=RATE):
    """Does the sound rise and fall with this person's lips? Correlation between mouth openness
    and loudness at the same moments: about 0.3 or more when it is their voice, near 0 when the
    sound is someone else (or the lips did not move). None when there is too little to tell."""
    if len(mouth_track) < 8 or audio.size < rate // 2:
        return None
    half = int(rate * 0.06)
    lips, loud = [], []
    for t, v in mouth_track:
        i = int((t - t0) * rate)
        if half <= i < audio.size - half:
            w = audio[i - half:i + half]
            lips.append(v)
            loud.append(20 * np.log10(np.sqrt(np.mean(w * w)) + 1e-6))
    if len(lips) < 8:
        return None
    a, b = np.asarray(lips), np.asarray(loud)
    if a.std() < 0.02 or b.std() < 1.0:  # lips still, or the sound flat: no evidence either way
        return 0.0 if a.std() < 0.02 else None
    return round(float(np.corrcoef(a, b)[0, 1]), 2)


def word_prompt(words, limit=600):
    """Whisper's prompt: "CoreIQ, PyTorch, Sam." (it keeps about 224 tokens)."""
    out = ""
    for w in words:
        nxt = f"{out}, {w}" if out else w
        if len(nxt) > limit:
            break
        out = nxt
    return f"{out}." if out else ""


class Whisper:
    def __init__(self, model_dir=None, threads=8):
        self.model_dir = model_dir or os.path.join(ROOT, "models", "whisper-small.en")
        self.threads = threads
        self._model = None

    def available(self):
        return os.path.isfile(os.path.join(self.model_dir, "model.bin"))

    def load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self.model_dir, device="cpu", compute_type="int8", cpu_threads=self.threads)
            self.transcribe(np.zeros(RATE, np.float32))  # first call sets things up; do it now, not mid-dictation
        return self._model

    def transcribe(self, audio, words=()):
        """Returns (text, stats). stats: avg_logprob (closer to 0 is surer), no_speech, ms."""
        model = self.load()
        t = time.perf_counter()
        segments, _info = model.transcribe(
            audio, language="en", beam_size=1, best_of=1, temperature=0.0,
            condition_on_previous_text=False, without_timestamps=True, vad_filter=False,
            initial_prompt=word_prompt(words) or None,
        )
        texts, lp, ns, toks = [], [], [], 0
        for s in segments:
            texts.append(s.text)
            n = max(1, len(s.tokens))
            lp.append(s.avg_logprob * n)
            toks += n
            ns.append(s.no_speech_prob)
        text = " ".join(x.strip() for x in texts).strip()
        stats = {"whisper_ms": int((time.perf_counter() - t) * 1000),
                 "avg_logprob": round(sum(lp) / toks, 3) if toks else None,
                 "no_speech": round(max(ns), 3) if ns else None}
        return text, stats
