"""The live view's tracking drawing: size, mirroring and fine lines, without a camera."""
import unittest
from types import SimpleNamespace

import numpy as np

from sd import tracking


def mesh_with_one_lip_line():
    return SimpleNamespace(faint=[], lips=[(0, 1)])


class DrawTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((360, 640, 3), 100, np.uint8)

    def test_no_face_is_just_the_frame_at_view_size(self):
        img = tracking.draw(self.rgb, None, None, None, (360, 202))
        self.assertEqual(img.size, (360, 202))
        a = np.asarray(img)
        self.assertEqual(a.min(), a.max())  # nothing drawn

    def test_lines_are_drawn_after_scaling_and_mirrored(self):
        # A horizontal lip line across the left quarter of the camera frame...
        pts = np.zeros((2, 2), np.float32)
        pts[0], pts[1] = (40, 180), (120, 180)
        a = np.asarray(tracking.draw(self.rgb, pts, None, mesh_with_one_lip_line(), (320, 180))).astype(int)
        green = (a[..., 1] - a[..., 0]) > 40
        ys, xs = np.nonzero(green)
        # ...lands on the right of the mirrored view, half size, and stays a hairline.
        self.assertTrue(xs.min() >= 320 - 61 and xs.max() <= 320 - 19)
        self.assertLessEqual(ys.max() - ys.min(), 2)

    def test_alignment_points_are_small(self):
        kp = np.array([[280, 150], [360, 150], [320, 190], [320, 230]], np.float64)
        a = np.asarray(tracking.draw(self.rgb, None, kp, None, (360, 202))).astype(int)
        bright = a.sum(axis=2) > 600
        # the nose point (mirrored) covers a few pixels, not a blob
        x, y = 360 - 1 - 320 * 360 / 640, 190 * 202 / 360
        patch = bright[int(y) - 6:int(y) + 7, int(x) - 6:int(x) + 7]
        self.assertTrue(0 < patch.sum() <= 13)


if __name__ == "__main__":
    unittest.main()
