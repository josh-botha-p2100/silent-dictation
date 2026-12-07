"""Quiet microphones and whispers are brought up before voice detection and Whisper."""
import unittest

import numpy as np

from sd.voice import analyse, boost


class BoostTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        t = np.arange(16000 * 3) / 16000
        self.room = rng.normal(0, 2e-5, t.size).astype(np.float32)
        gate = (np.sin(2 * np.pi * 3 * t) > 0).astype(np.float32)
        self.whisper = rng.normal(0, 6e-4, t.size).astype(np.float32) * gate + self.room

    def test_a_whisper_becomes_speech(self):
        self.assertFalse(analyse(self.whisper)["voiced"])
        out, gain = boost(self.whisper)
        self.assertGreater(gain, 1.5)
        self.assertTrue(analyse(out)["voiced"])

    def test_room_noise_alone_stays_quiet(self):
        out, _ = boost(self.room)
        self.assertFalse(analyse(out)["voiced"])

    def test_normal_speech_and_silence_are_left_alone(self):
        loud = np.random.default_rng(1).normal(0, 0.2, 16000).astype(np.float32)
        self.assertEqual(boost(loud)[1], 1.0)
        self.assertEqual(boost(np.zeros(16000, np.float32))[1], 1.0)
        self.assertEqual(boost(np.zeros(0, np.float32))[1], 1.0)


if __name__ == "__main__":
    unittest.main()
