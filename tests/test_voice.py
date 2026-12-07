"""Signal and decoder regressions without a microphone or model download."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sd.voice import RATE, Whisper, analyse, lip_sync, word_prompt


class VoiceTests(unittest.TestCase):
    def test_silence_does_not_load_or_prompt_a_model(self):
        whisper = Whisper()
        whisper.load = Mock(side_effect=AssertionError("must not decode silence"))
        for audio in (np.zeros(0, np.float32), np.zeros(RATE, np.float32)):
            text, stats = whisper.transcribe(audio, ["Inventedword"])
            self.assertEqual(text, "")
            self.assertEqual(stats["speech_seconds"], 0)
        whisper.load.assert_not_called()

    def test_quiet_speech_reaches_vad_and_keeps_its_transcript(self):
        whisper = Whisper()
        segment = SimpleNamespace(text=" Quiet words.", tokens=[1, 2], avg_logprob=-0.2, no_speech_prob=0.1)
        model = Mock()
        model.transcribe.return_value = (iter([segment]), SimpleNamespace(duration_after_vad=0.9))
        whisper._model = model
        audio = (0.001 * np.sin(np.arange(RATE) / 10)).astype(np.float32)
        text, stats = whisper.transcribe(audio, ["PyTorch"])
        self.assertEqual(text, "Quiet words.")
        self.assertEqual(stats["speech_seconds"], 0.9)
        kwargs = model.transcribe.call_args.kwargs
        self.assertTrue(kwargs["vad_filter"])
        self.assertEqual(kwargs["initial_prompt"], "PyTorch.")
        self.assertFalse(kwargs["condition_on_previous_text"])

    def test_vad_rejecting_noise_leaves_no_text(self):
        whisper = Whisper()
        whisper._model = Mock()
        whisper._model.transcribe.return_value = (iter([]), SimpleNamespace(duration_after_vad=0.0))
        text, stats = whisper.transcribe(np.random.default_rng(10).normal(0, 0.01, RATE).astype(np.float32))
        self.assertEqual(text, "")
        self.assertIsNone(stats["avg_logprob"])
        self.assertEqual(stats["speech_seconds"], 0.0)

    def test_invalid_samples_are_reported(self):
        with self.assertRaisesRegex(ValueError, "invalid samples"):
            Whisper().transcribe(np.asarray([np.nan, 0], np.float32))

    def test_missing_or_flat_lips_are_inconclusive(self):
        audio = np.sin(np.arange(2 * RATE) / 20).astype(np.float32)
        self.assertIsNone(lip_sync([], audio, 0))
        track = [(float(t), 0.2) for t in np.arange(0, 2, 0.04)]
        self.assertIsNone(lip_sync(track, audio, 0))
        self.assertIsNone(lip_sync(track, audio, float("nan")))

    def test_sync_tolerates_camera_delay(self):
        t = np.arange(3 * RATE) / RATE
        envelope = lambda x: 0.05 + 0.035 * np.sin(2 * np.pi * 2.2 * x)
        audio = (envelope(t) * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        # Camera timestamps arrive 120 ms after the matching sound.
        track = [(float(x + 0.12), float(envelope(x) * 6)) for x in np.arange(0.2, 2.8, 0.04)]
        self.assertGreater(lip_sync(track, audio, 0), 0.9)

    def test_dynamic_range_is_not_a_speech_test(self):
        t = np.arange(RATE) / RATE
        info = analyse((0.02 * np.sin(2 * np.pi * 200 * t)).astype(np.float32))
        self.assertGreater(info["peak"], 0.01)
        self.assertLess(info["snr_db"], 1)

    def test_custom_word_prompt_ignores_invalid_entries(self):
        self.assertEqual(word_prompt([None, "", "  Sam  Smith ", 42, "PyTorch"]), "Sam Smith, PyTorch.")


if __name__ == "__main__":
    unittest.main()
