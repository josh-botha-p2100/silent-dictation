"""Webcam capture on its own thread.

Opens on the first press, stays warm for a while after the last use (so the next press is
instant), then closes so the camera light goes off. While recording it keeps grey frames,
their timestamps and face keypoints in memory only. Nothing is written to disk.
"""
import threading
import time

import cv2
import numpy as np


def mouth_open(pts):
    """0 (closed) to 1 (wide open): inner-lip gap over mouth width, from the face mesh
    (points 13/14 are the inner lips, 61/291 the mouth corners)."""
    if pts is None:
        return 0.0
    gap = float(np.linalg.norm(pts[13] - pts[14]))
    width = float(np.linalg.norm(pts[61] - pts[291])) or 1.0
    return float(min(1.0, max(0.0, (gap / width - 0.03) / 0.30)))


class Camera:
    def __init__(self, finder, index=0, width=640, height=480, keep_warm_s=60, max_seconds=30, mesh=None):
        self.finder = finder
        self.mesh = mesh  # sd.tracking.Mesh for the live view, or None
        self.view = None  # latest frame + tracking for the live view
        self._n = 0
        self.index = index
        self.width = width
        self.height = height
        self.keep_warm_s = keep_warm_s
        self.max_seconds = max_seconds
        self._lock = threading.Lock()
        self._thread = None
        self._running = False
        self._cap = None
        self._recording = False
        self._first_frame = threading.Event()
        self._wake = threading.Event()
        self._generation = 0
        self._last_used = 0.0
        self.open_ms = None
        self.ok = None
        self.error = None
        self.last_mouth_track = []
        self._reset()

    def _reset(self):
        self.frames, self.stamps, self.keypoints = [], [], []
        self.view = None
        self.mouth = 0.0
        self.mouth_track = []

    # ---- public -----------------------------------------------------------------------
    def start(self):
        """Begin a recording. Returns immediately; `wait_first_frame` says when it is live."""
        with self._lock:
            self._generation += 1
            self._reset()
            self._first_frame.clear()
            self._recording = True
            self._last_used = time.monotonic()
            self.ok, self.error = None, None
            if not self._running:
                self._running = True
                self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
                self._thread.start()
            self._wake.set()

    def wait_first_frame(self, timeout=None):
        if not self._first_frame.wait(timeout):
            return False
        with self._lock:
            return self.ok is True and bool(self.frames)

    def stop(self):
        """End the recording and hand back (grey frames, keypoints, timestamps)."""
        with self._lock:
            self._generation += 1
            self._recording = False
            self._last_used = time.monotonic()
            out = (self.frames, self.keypoints, self.stamps)
            self.last_mouth_track = self.mouth_track  # (time, mouth openness) for the sync check
            self._reset()
            self._wake.set()
        return out

    def face_seen_recently(self, window=8):
        with self._lock:
            recent = self.keypoints[-window:]
        if not recent:
            return None
        return any(k is not None for k in recent)

    def head_turn_recently(self, window=8):
        """Median head turn over the last few frames with a face (0 = facing the camera)."""
        from .engine import head_turn

        with self._lock:
            recent = [k for k in self.keypoints[-window:] if k is not None]
        if not recent:
            return 0.0
        turns = sorted(head_turn(k) for k in recent)
        return turns[len(turns) // 2]

    def seconds_recorded(self):
        with self._lock:
            if len(self.stamps) < 2:
                return 0.0
            return self.stamps[-1] - self.stamps[0]

    def close(self):
        with self._lock:
            self._running = False
            self._recording = False
            self._generation += 1
            self._wake.set()
            thread = self._thread
        if thread and thread is not threading.current_thread():
            thread.join(timeout=3)

    # ---- thread -----------------------------------------------------------------------
    def _open(self):
        t0 = time.perf_counter()
        # Media Foundation opens in about 0.4 s here; DirectShow with MJPG took 5.5 s.
        cap = cv2.VideoCapture(self.index, cv2.CAP_MSMF)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.open_ms = int((time.perf_counter() - t0) * 1000)
        return cap

    def _loop(self):
        # A single worker owns the handle across takes. It closes the device when idle,
        # then sleeps until start(), so rapid stop/start never races two camera workers.
        cap = None
        failed_since = None
        generation = -1
        try:
            while True:
                with self._lock:
                    if not self._running or self._thread is not threading.current_thread():
                        break
                    recording, generation = self._recording, self._generation
                    idle = not recording and time.monotonic() - self._last_used >= self.keep_warm_s
                if idle and cap is not None:
                    cap.release()
                    cap, self._cap = None, None
                if cap is None:
                    if not recording:
                        self._wake.wait()
                        self._wake.clear()
                        continue
                    cap = self._open()
                    self._cap = cap
                    if not cap.isOpened():
                        self._failed(generation, "Could not open the camera")
                        cap.release()
                        cap, self._cap = None, None
                        continue
                # Capture the generation BEFORE read/detection: a frame that started
                # in the previous take must not land in a new take after a quick tap.
                ok, frame = cap.read()
                now = time.perf_counter()
                if not ok:
                    failed_since = failed_since or now
                    if now - failed_since >= 2.0:
                        self._failed(generation, "Camera stopped delivering frames")
                        cap.release()
                        cap, self._cap = None, None
                        failed_since = None
                    time.sleep(0.01)
                    continue
                failed_since = None
                if recording:
                    # Find the face on a half-size copy (fast enough for 30 fps at 720p);
                    # the full-size grey frame is what the lip model gets.
                    small = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2),
                                       interpolation=cv2.INTER_AREA)
                    small_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                    kp_small = self.finder.find(small_rgb)
                    scale = np.array([frame.shape[1] / small.shape[1], frame.shape[0] / small.shape[0]])
                    kp = None if kp_small is None else kp_small * scale
                    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    self._n += 1
                    view, mouth = None, None
                    if self.mesh is not None and self._n % 2 == 0:
                        # The live view and the capsule's waveform: every other frame is plenty.
                        pts = self.mesh.points(small_rgb)
                        view = {"rgb": small_rgb, "mesh": pts, "kp": kp_small, "grey": grey, "kp_full": kp}
                        mouth = mouth_open(pts) if pts is not None else None
                    with self._lock:
                        if self._recording and generation == self._generation:
                            if view is not None:
                                self.view = view
                                self.mouth = mouth or 0.0
                                if mouth is not None:
                                    self.mouth_track.append((now, mouth))
                            self.frames.append(grey)
                            self.keypoints.append(kp)
                            self.stamps.append(now)
                            self.ok, self.error = True, None
                            self._first_frame.set()
                            if len(self.stamps) > 1 and self.stamps[-1] - self.stamps[0] > self.max_seconds:
                                self._recording = False
                                self._last_used = time.monotonic()
        except Exception as exc:
            with self._lock:
                if self._thread is threading.current_thread():
                    self._running = False
            self._failed(generation, str(exc))
        finally:
            if cap is not None:
                cap.release()
            with self._lock:
                if self._thread is threading.current_thread():
                    self._cap = None
                    self._running = False

    def _failed(self, generation, error):
        with self._lock:
            if generation == self._generation:
                self.ok, self.error = False, error
                self._recording = False
                self._first_frame.set()  # wake waiters, but wait_first_frame returns False
