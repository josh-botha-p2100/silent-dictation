"""Microphone capture alongside the camera. Opens on key press, closes when you stop (like
the camera). Audio stays in memory; nothing is written to disk."""
import bisect
import threading
import time
from collections import deque

import numpy as np

RATE = 16000  # what Whisper wants


class Mic:
    def __init__(self, device=None, voice_rms=0.004, confirm_s=0.3, window_s=0.8):
        self.device = device
        # "Heard you": at least confirm_s of blocks louder than voice_rms within the last
        # window_s. On 8 Dec Josh's talking sat at 0.02 to 0.03 RMS, his mouthed and silent
        # takes peaked at 0.0009 to 0.0017, room noise 0.00002 to 0.0008. A whisper stays
        # under it on purpose: the camera keeps watching and lips can help.
        self.voice_rms = voice_rms
        self.confirm_s = confirm_s
        self.window_s = window_s
        self.heard_at = None  # perf_counter time speech was first confirmed this take, or None
        self._loud = deque()  # (block end time, seconds of that block that were loud)
        self._stream = None
        self._chunks = []
        self._offsets = []  # device-rate sample index where each chunk starts
        self._n = 0  # device-rate samples captured so far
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
            self._offsets.append(self._n)
            self._chunks.append(mono)
            self._n += mono.size
        rms = float(np.sqrt(np.mean(mono * mono)) + 1e-9)
        # speech is roughly 0.01 to 0.2 RMS on this mic; map to 0..1 on a log scale
        self.level = float(min(1.0, max(0.0, (20 * np.log10(rms) + 52) / 36)))
        self._note_loudness(rms, mono.size / self._rate, time.perf_counter())

    def _note_loudness(self, rms, block_s, now):
        """Sets heard_at once talking is clear. Only the audio callback calls this."""
        if self.heard_at is not None:
            return
        self._loud.append((now, block_s if rms >= self.voice_rms else 0.0))
        while self._loud and now - self._loud[0][0] > self.window_s:
            self._loud.popleft()
        if sum(s for _, s in self._loud) >= self.confirm_s:
            self.heard_at = now

    def samples(self):
        """Samples captured so far, counted at 16 kHz (Whisper's rate)."""
        with self._lock:
            n = self._n
        return n if self._rate == RATE else int(n * RATE / self._rate)

    def slice(self, start, end):
        """Audio from sample start to end (16 kHz counts) while still recording, copying
        only the chunks it needs, so a long take can be transcribed in pieces."""
        rate = self._rate
        a = start if rate == RATE else int(start * rate / RATE)
        b = end if rate == RATE else int(end * rate / RATE)
        with self._lock:
            if b <= a or not self._chunks:
                return np.zeros(0, np.float32)
            i = max(0, bisect.bisect_right(self._offsets, a) - 1)
            j = bisect.bisect_left(self._offsets, b)
            base = self._offsets[i]
            part = np.concatenate(self._chunks[i:j])
        part = part[a - base:b - base]
        if rate != RATE and part.size:
            from math import gcd
            from scipy.signal import resample_poly

            divisor = gcd(RATE, rate)
            part = resample_poly(part, RATE // divisor, rate // divisor).astype(np.float32)
        return part

    def start(self):
        if self._stream is not None:
            return self.ok
        with self._lock:
            self._chunks = []
            self._offsets = []
            self._n = 0
            self._accepting = True
        self.heard_at = None
        self._loud = deque()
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
                self._chunks, self._offsets, self._n = [], [], 0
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
            self._offsets, self._n = [], 0
        audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
        if audio.size and self._rate != RATE:
            from math import gcd
            from scipy.signal import resample_poly

            divisor = gcd(RATE, self._rate)
            audio = resample_poly(audio, RATE // divisor, self._rate // divisor).astype(np.float32)
        return audio
