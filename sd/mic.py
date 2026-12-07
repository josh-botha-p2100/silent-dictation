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
        self.overflow_count = 0
        self.timing_ok = True
        self._accepting = False
        self._rate = RATE

    def _callback(self, indata, frames, time_info, status):
        mono = indata[:, 0].copy()
        with self._lock:
            if not self._accepting:
                return
            if not self._chunks:
                # PortAudio timestamps share its clock. Translate ADC time to the
                # camera's perf_counter clock, accounting for input buffering.
                now = time.perf_counter()
                adc = getattr(time_info, "inputBufferAdcTime", 0.0)
                current = getattr(time_info, "currentTime", 0.0)
                delay = current - adc
                if adc > 0 and current > 0 and 0 <= delay <= 5:
                    self.t0 = now - delay
                else:
                    self.t0 = now - frames / self._rate
                    self.timing_ok = False
            if getattr(status, "input_overflow", False):
                self.overflow_count += 1
                self.timing_ok = False
            self._chunks.append(mono)
        rms = float(np.sqrt(np.mean(mono * mono)) + 1e-9)
        # speech is roughly 0.01 to 0.2 RMS on this mic; map to 0..1 on a log scale
        self.level = float(min(1.0, max(0.0, (20 * np.log10(rms) + 52) / 36)))

    def start(self):
        if self._stream is not None:
            return self.ok
        with self._lock:
            self._chunks = []
            self._accepting = True
        self.level = 0.0
        self.t0 = 0.0
        self.overflow_count = 0
        self.timing_ok = True
        self.ok, self.error = True, None
        stream = None
        try:
            import sounddevice as sd

            self._rate = RATE
            try:
                sd.check_input_settings(device=self.device, channels=1, dtype="float32", samplerate=RATE)
            except sd.PortAudioError:
                # Some devices only accept their native rate. Convert after capture
                # so Whisper still receives 16 kHz audio and timing uses the real rate.
                self._rate = int(sd.query_devices(self.device, "input")["default_samplerate"])
            stream = sd.InputStream(samplerate=self._rate, channels=1, dtype="float32", blocksize=0,
                                    device=self.device, callback=self._callback)
            stream.start()
            self._stream = stream
        except Exception as e:  # no mic, or in use exclusively by another app
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            with self._lock:
                self._accepting = False
                self._chunks = []
            self._stream, self.ok, self.error = None, False, str(e)
        return self.ok

    def stop(self):
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception as e:
                self.ok, self.error = False, str(e)
            finally:
                try:
                    self._stream.close()
                except Exception as e:
                    self.ok, self.error = False, str(e)
                self._stream = None
        self.level = 0.0
        with self._lock:
            self._accepting = False
            chunks, self._chunks = self._chunks, []
        audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
        if audio.size and self._rate != RATE:
            from math import gcd
            from scipy.signal import resample_poly

            divisor = gcd(RATE, self._rate)
            audio = resample_poly(audio, RATE // divisor, self._rate // divisor).astype(np.float32)
        return audio
