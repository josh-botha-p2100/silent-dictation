"""Microphone clock, lifecycle and sample-rate regressions using fake streams."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sd.mic import Mic, RATE


def device(stream=None):
    return SimpleNamespace(InputStream=Mock(return_value=stream or Mock()), check_input_settings=Mock(),
                           query_devices=Mock(return_value={"default_samplerate": 48000}),
                           PortAudioError=RuntimeError)


class MicTests(unittest.TestCase):
    def test_first_sample_uses_adc_time_not_callback_duration(self):
        mic = Mic()
        with patch.dict(sys.modules, {"sounddevice": device()}):
            self.assertTrue(mic.start())
        with patch("sd.mic.time.perf_counter", return_value=100):
            mic._callback(np.ones((480, 1), np.float32), 480,
                          SimpleNamespace(currentTime=30, inputBufferAdcTime=29.8), SimpleNamespace(input_overflow=False))
        self.assertAlmostEqual(mic.t0, 99.8)
        self.assertTrue(mic.timing_ok)
        self.assertEqual(mic.stop().size, 480)

    def test_missing_adc_time_marks_timing_inconclusive(self):
        mic = Mic()
        with patch.dict(sys.modules, {"sounddevice": device()}):
            mic.start()
        with patch("sd.mic.time.perf_counter", return_value=100):
            mic._callback(np.ones((480, 1), np.float32), 480, SimpleNamespace(), SimpleNamespace())
        self.assertAlmostEqual(mic.t0, 99.97)
        self.assertFalse(mic.timing_ok)
        mic.stop()

    def test_start_failure_closes_the_opened_stream(self):
        stream = Mock()
        stream.start.side_effect = RuntimeError("exclusive device")
        mic = Mic()
        with patch.dict(sys.modules, {"sounddevice": device(stream)}):
            self.assertFalse(mic.start())
        stream.close.assert_called_once()
        self.assertEqual(mic.error, "exclusive device")
        self.assertEqual(mic.stop().size, 0)

    def test_stop_failure_still_closes_and_late_callbacks_are_ignored(self):
        stream = Mock()
        stream.stop.side_effect = RuntimeError("device unplugged")
        mic = Mic()
        with patch.dict(sys.modules, {"sounddevice": device(stream)}):
            mic.start()
        mic.stop()
        stream.close.assert_called_once()
        self.assertFalse(mic.ok)
        mic._callback(np.ones((480, 1), np.float32), 480, SimpleNamespace(), SimpleNamespace())
        self.assertEqual(mic.stop().size, 0)

    def test_duplicate_start_does_not_lose_the_live_stream(self):
        fake = device()
        mic = Mic()
        with patch.dict(sys.modules, {"sounddevice": fake}):
            mic.start()
            mic.start()
        fake.InputStream.assert_called_once()
        mic.stop()

    def test_overflow_disables_timing_evidence(self):
        mic = Mic()
        with patch.dict(sys.modules, {"sounddevice": device()}):
            mic.start()
        mic._callback(np.ones((480, 1), np.float32), 480,
                      SimpleNamespace(currentTime=20, inputBufferAdcTime=19.9), SimpleNamespace(input_overflow=True))
        self.assertEqual(mic.overflow_count, 1)
        self.assertFalse(mic.timing_ok)
        mic.stop()

    def test_native_rate_is_resampled_to_whisper_rate(self):
        mic = Mic()
        fake = device()
        fake.check_input_settings.side_effect = RuntimeError("unsupported sample rate")
        with patch.dict(sys.modules, {"sounddevice": fake}):
            self.assertTrue(mic.start())
        self.assertEqual(fake.InputStream.call_args.kwargs["samplerate"], 48000)
        samples = np.sin(2 * np.pi * 400 * np.arange(48000) / 48000).astype(np.float32)
        mic._callback(samples[:, None], len(samples),
                      SimpleNamespace(currentTime=20, inputBufferAdcTime=19), SimpleNamespace())
        audio = mic.stop()
        self.assertEqual(audio.size, RATE)
        self.assertEqual(audio.dtype, np.float32)
        strongest_bin = np.argmax(np.abs(np.fft.rfft(audio)))
        self.assertEqual(strongest_bin, 400)


if __name__ == "__main__":
    unittest.main()
