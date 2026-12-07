"""Camera lifecycle tests use fake frames and never open a real webcam."""
import threading
import time
import unittest
from unittest.mock import Mock

import numpy as np

from sd.camera import Camera


def eventually(check, timeout=2):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.005)
    return False


class Capture:
    def __init__(self, opened=True):
        self.opened = opened
        self.released = threading.Event()
        self.n = 0

    def isOpened(self):
        return self.opened

    def read(self):
        time.sleep(0.005)
        self.n += 1
        return True, np.full((48, 64, 3), min(self.n, 255), np.uint8)

    def release(self):
        self.released.set()


class CameraTests(unittest.TestCase):
    def make(self, finder=None, cap=None):
        camera = Camera(finder or Mock(find=Mock(return_value=None)), keep_warm_s=0)
        camera._open = Mock(return_value=cap or Capture())
        self.addCleanup(camera.close)
        return camera

    def test_failed_open_never_reports_camera_live(self):
        cap = Capture(opened=False)
        camera = self.make(cap=cap)
        camera.start()
        self.assertFalse(camera.wait_first_frame(1))
        self.assertFalse(camera.ok)
        self.assertIn("open", camera.error)
        self.assertTrue(cap.released.wait(1))

    def test_idle_closes_device_and_next_take_reopens_on_same_worker(self):
        first, second = Capture(), Capture()
        camera = self.make()
        camera._open.side_effect = [first, second]
        camera.start()
        self.assertTrue(camera.wait_first_frame(1))
        worker = camera._thread
        camera.stop()
        self.assertTrue(first.released.wait(1))
        camera.start()
        self.assertTrue(camera.wait_first_frame(1))
        self.assertIs(camera._thread, worker)
        self.assertFalse(second.released.is_set())

    def test_frame_in_flight_cannot_leak_into_next_take(self):
        entered, proceed = threading.Event(), threading.Event()
        calls = []

        def find(rgb):
            calls.append(int(rgb[0, 0, 0]))
            if len(calls) == 1:
                entered.set()
                proceed.wait(2)
            return None

        camera = self.make(finder=Mock(find=find))
        self.addCleanup(proceed.set)
        camera.start()
        self.assertTrue(entered.wait(1))
        camera.stop()
        camera.start()
        proceed.set()
        self.assertTrue(camera.wait_first_frame(1))
        frames, _, _ = camera.stop()
        self.assertTrue(frames)
        self.assertTrue(all(int(frame[0, 0]) > 1 for frame in frames))

    def test_mesh_work_in_flight_cannot_leak_mouth_track(self):
        entered, proceed = threading.Event(), threading.Event()

        def points(rgb):
            if not entered.is_set():
                entered.set()
                proceed.wait(2)
            return np.zeros((468, 2), np.float32)

        camera = self.make()
        camera.mesh = Mock(points=points)
        camera._n = 1
        self.addCleanup(proceed.set)
        camera.start()
        self.assertTrue(entered.wait(1))
        camera.stop()
        cut = time.perf_counter()
        camera.start()
        proceed.set()
        self.assertTrue(eventually(lambda: bool(camera.mouth_track)))
        camera.stop()
        self.assertTrue(all(stamp > cut for stamp, _ in camera.last_mouth_track))

    def test_close_releases_camera_and_ends_worker(self):
        cap = Capture()
        camera = self.make(cap=cap)
        camera.start()
        self.assertTrue(camera.wait_first_frame(1))
        camera.close()
        self.assertTrue(cap.released.is_set())
        self.assertFalse(camera._thread.is_alive())


if __name__ == "__main__":
    unittest.main()
