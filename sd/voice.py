"""Local speech recognition and supporting audio/video timing measurements.

Loudness and lip correlation are hints, not speaker identification. Whisper's VAD
decides whether audio contains speech before attempting to decode words.
"""
import os
import threading
import time

import numpy as np

from .config import ROOT

RATE = 16000


def analyse(audio, rate=RATE):
    """Loudness and estimated dynamic range from 20 ms frames, not a speech detector.

    The percentile-based ``snr_db`` is retained for history compatibility. Continuous
    speech can have little dynamic range, so it must not veto a good transcript.
    """
    audio = np.nan_to_num(np.asarray(audio, dtype=np.float32).reshape(-1))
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


def boost(audio, target=0.3, max_gain=60.0):
    """Bring quiet microphone audio up so voice detection and Whisper can hear it.

    On 7 Dec a whisper reached Whisper at a peak of 0.0016 (room noise 0.00002): clean, just
    very quiet, so voice detection dropped it and Whisper guessed a sentence. The loudest
    part (99.9th percentile, so one click does not set the level) goes to about -10 dBFS,
    with at most 60x (35 dB) gain. Returns (audio, gain)."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return audio, 1.0
    level = float(np.percentile(np.abs(audio), 99.9))
    if level <= 1e-6:
        return audio, 1.0
    gain = min(max_gain, target / level)
    if gain <= 1.5:
        return audio, 1.0
    return np.clip(audio * gain, -1.0, 1.0), round(gain, 1)


def lip_sync(mouth_track, audio, t0, rate=RATE):
    """Best envelope correlation within 160 ms of capture delay, or None.

    Webcams and microphones buffer by different amounts. A low result is inconclusive:
    lip shape does not always follow loudness, even for the person who is speaking.
    Never use this score alone to reject speech or identify its speaker.
    """
    if len(mouth_track) < 8 or audio.size < rate // 2 or not np.isfinite(t0):
        return None
    track = np.asarray(mouth_track, dtype=np.float64)
    track = track[np.isfinite(track).all(axis=1)]
    if len(track) < 8 or not np.isfinite(audio).all():
        return None
    half = int(rate * 0.06)
    scores = []
    for lag in np.linspace(-0.16, 0.16, 9):
        indices = ((track[:, 0] - t0 + lag) * rate).astype(np.int64)
        valid = (indices >= half) & (indices < audio.size - half)
        if np.count_nonzero(valid) < 8:
            continue
        a = track[valid, 1]
        b = np.asarray([
            20 * np.log10(np.sqrt(np.mean(audio[i - half:i + half] ** 2)) + 1e-6)
            for i in indices[valid]
        ])
        if a.std() < 0.02 or b.std() < 1.0:
            continue  # flat or missing evidence is not proof of someone else's speech
        scores.append(float(np.corrcoef(a, b)[0, 1]))
    return round(max(scores), 2) if scores else None


def word_prompt(words, limit=600):
    """Whisper's prompt: "CoreIQ, PyTorch, Sam." (it keeps about 224 tokens)."""
    out = ""
    for w in words:
        if not isinstance(w, str) or not w.strip():
            continue
        w = " ".join(w.split())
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
        # One decode at a time: a long take is transcribed in pieces while you talk
        # (sd/stream.py) and the wake-up call can land at the same moment.
        self._lock = threading.Lock()

    def available(self):
        return os.path.isfile(os.path.join(self.model_dir, "model.bin"))

    def load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self.model_dir, device="cpu", compute_type="int8", cpu_threads=self.threads)
        return self._model

    def transcribe(self, audio, words=(), prior=""):
        """Returns (text, stats). stats: avg_logprob (closer to 0 is surer), no_speech, ms.

        prior: the words just before this audio (the last piece of a long take), so a
        sentence cut in two still reads as one. no_speech is the token-weighted mean over
        segments; one unsure moment in a clear 19 s take (max 0.42 on 8 Dec) sent it to
        lip reading. The worst segment is kept as no_speech_max."""
        t = time.perf_counter()
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if not np.isfinite(audio).all():
            raise ValueError("Microphone audio contains invalid samples")
        empty = {"whisper_ms": 0, "avg_logprob": None, "no_speech": None, "speech_seconds": 0.0, "tokens": 0}
        # Only exact/near digital silence is skipped here. Quiet speech still reaches
        # VAD; the former peak threshold of .012 rejected soft voices and whispers.
        if audio.size == 0 or float(np.max(np.abs(audio))) <= 1e-5:
            return "", empty
        prompt = " ".join(x for x in (word_prompt(words), " ".join(str(prior or "").split())[-300:]) if x)
        with self._lock:
            model = self.load()
            segments, result = model.transcribe(
                audio, language="en", beam_size=1, best_of=1, temperature=0.0,
                condition_on_previous_text=False, without_timestamps=True, vad_filter=True,
                vad_parameters={"threshold": 0.35, "min_silence_duration_ms": 500, "speech_pad_ms": 250},
                initial_prompt=prompt or None,
            )
            texts, lp, ns, toks = [], [], [], 0
            for s in segments:  # decoding happens here, so it stays inside the lock
                texts.append(s.text)
                n = max(1, len(s.tokens))
                lp.append(s.avg_logprob * n)
                ns.append((s.no_speech_prob, n))
                toks += n
        text = " ".join(x.strip() for x in texts).strip()
        stats = {"whisper_ms": int((time.perf_counter() - t) * 1000),
                 "avg_logprob": round(sum(lp) / toks, 3) if toks else None,
                 "no_speech": round(sum(p * n for p, n in ns) / toks, 3) if toks else None,
                 "no_speech_max": round(max(p for p, _ in ns), 3) if ns else None,
                 "speech_seconds": round(result.duration_after_vad, 3),
                 "tokens": toks}
        return text, stats
