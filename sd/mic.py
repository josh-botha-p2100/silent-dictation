"""Microphone capture alongside the camera. Opens on key press, closes when you stop (like
the camera). Audio stays in memory; nothing is written to disk."""
import threading
import time

import numpy as np

RATE = 16000  # what Whisper wants


class Mic:
    def __init__(self, device=None):
        self.device = device
        self._stream = None
        self._chunks = []
        self._lock = threading.Lock()
        self.level = 0.0  # 0..1, for the capsule's waveform
        self.t0 = 0.0
        self.ok = True
        self.error = None

    def _callback(self, indata, frames, time_info, status):
        mono = indata[:, 0].copy()
        with self._lock:
            if not self._chunks:
                # perf_counter time of the first sample, to line the sound up with the lips
                self.t0 = time.perf_counter() - frames / RATE
            self._chunks.append(mono)
        rms = float(np.sqrt(np.mean(mono * mono)) + 1e-9)
        # speech is roughly 0.01 to 0.2 RMS on this mic; map to 0..1 on a log scale
        self.level = float(min(1.0, max(0.0, (20 * np.log10(rms) + 52) / 36)))

    def start(self):
        import sounddevice as sd

        with self._lock:
            self._chunks = []
        self.level = 0.0
        try:
            self._stream = sd.InputStream(samplerate=RATE, channels=1, dtype="float32", blocksize=480,
                                          device=self.device, callback=self._callback)
            self._stream.start()
            self.ok, self.error = True, None
        except Exception as e:  # no mic, or in use exclusively by another app
            self._stream, self.ok, self.error = None, False, str(e)

    def stop(self):
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self.level = 0.0
        with self._lock:
            chunks, self._chunks = self._chunks, []
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
