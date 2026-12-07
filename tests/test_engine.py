"""Regression checks for invalid or incomplete video reaching the lip decoder."""
import unittest
from unittest.mock import Mock

import numpy as np

from sd.engine import LipReader, resample


KP = np.array([[20, 20], [40, 20], [30, 30], [30, 40]], dtype=float)


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.reader = LipReader.__new__(LipReader)
        self.reader.mouth_crops = Mock(side_effect=lambda frames, kps: np.repeat(
            (np.arange(len(frames), dtype=np.uint8) * 3)[:, None, None], 96 * 96, axis=1
        ).reshape(len(frames), 96, 96))
        self.reader.to_tensor = Mock(side_effect=lambda crops: crops)
        self.reader.decode = Mock(return_value=[("A short test.", 0.0)])
        self.frames = [np.zeros((64, 64), np.uint8)] * 50
        self.kps = [KP.copy() for _ in self.frames]
        self.stamps = np.arange(50) / 25

    def read(self, kps=None, stamps=None):
        return self.reader.read(self.frames, self.kps if kps is None else kps,
                                self.stamps if stamps is None else stamps)

    def test_empty_capture_returns_no_face(self):
        guesses, stats = self.reader.read([], [], [])
        self.assertEqual(guesses, [])
        self.assertEqual(stats["error"], "no face")
        self.reader.decode.assert_not_called()

    def test_one_face_cannot_be_interpolated_over_entire_recording(self):
        guesses, stats = self.read(kps=[None] * 24 + [KP] + [None] * 25)
        self.assertEqual(guesses, [])
        self.assertEqual(stats["error"], "face tracking lost")
        self.reader.mouth_crops.assert_not_called()

    def test_long_face_dropout_rejected_despite_good_overall_coverage(self):
        kps = self.kps.copy()
        kps[18:31] = [None] * 13
        _, stats = self.read(kps=kps)
        self.assertEqual(stats["error"], "face tracking lost")
        self.assertGreater(stats["face_ratio"], 0.6)

    def test_brief_detection_dropout_still_decodes(self):
        kps = self.kps.copy()
        kps[18:20] = [None, None]
        guesses, stats = self.read(kps=kps)
        self.assertTrue(guesses)
        self.assertNotIn("error", stats)
        self.reader.decode.assert_called_once()

    def test_camera_stall_is_not_filled_with_still_frames(self):
        stamps = self.stamps.copy()
        stamps[25:] += 0.7
        _, stats = self.read(stamps=stamps)
        self.assertEqual(stats["error"], "camera frames missing")
        self.reader.decode.assert_not_called()

    def test_invalid_landmarks_count_as_missing(self):
        for kp in (np.zeros((4, 2)), np.full((4, 2), np.nan), np.zeros((2, 2))):
            with self.subTest(kp=kp):
                _, stats = self.read(kps=[kp] * 50)
                self.assertEqual(stats["error"], "no face")

    def test_frozen_mouth_image_does_not_produce_invented_words(self):
        self.reader.mouth_crops.side_effect = None
        self.reader.mouth_crops.return_value = np.full((50, 96, 96), 128, np.uint8)
        _, stats = self.read()
        self.assertEqual(stats["error"], "no mouth movement")
        self.reader.decode.assert_not_called()

    def test_misaligned_capture_rejected(self):
        _, stats = self.read(kps=self.kps[:-1])
        self.assertEqual(stats["error"], "incomplete recording")
        _, stats = self.read(stamps=self.stamps[::-1])
        self.assertEqual(stats["error"], "invalid capture timing")

    def test_failed_mouth_crop_does_not_reach_decoder(self):
        self.reader.mouth_crops.side_effect = Exception("too much bias in height")
        _, stats = self.read()
        self.assertEqual(stats["error"], "mouth crop failed")
        self.reader.decode.assert_not_called()


class ResampleTests(unittest.TestCase):
    def test_uses_nearest_frames_at_model_rate(self):
        np.testing.assert_array_equal(resample([5, 5.03, 5.1], 3), [0, 1, 2])

    def test_one_frame_and_empty_are_supported(self):
        np.testing.assert_array_equal(resample([5], 1), [0])
        self.assertEqual(resample([], 0).size, 0)

    def test_bad_timestamps_have_actionable_errors(self):
        for ts, count in (([], 1), ([0, np.nan], 2), ([2, 1], 2)):
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                resample(ts, count)


if __name__ == "__main__":
    unittest.main()
