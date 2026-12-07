"""Routing and cancellation regressions, without recording or pasting real input."""
import queue
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from sd.config import DEFAULTS
from sd.routing import choose_route
from dictate import App


class RoutingTests(unittest.TestCase):
    def test_confident_speech_does_not_depend_on_mouth_correlation_or_loudness(self):
        mode, _ = choose_route("Please send it on Friday.", {
            "avg_logprob": -0.3, "no_speech": 0.04, "lip_sync": -0.2, "snr_db": 3})
        self.assertEqual(mode, "voice")

    def test_uncertain_speech_can_use_lip_alternatives(self):
        self.assertEqual(choose_route("Please send it.", {
            "avg_logprob": -0.8, "no_speech": 0.2})[0], "voice+lips")

    def test_missing_or_invalid_confidence_does_not_pass(self):
        for stats in ({}, {"avg_logprob": float("nan"), "no_speech": 0.1},
                      {"avg_logprob": -1.4, "no_speech": 0.1},
                      {"avg_logprob": -0.2, "no_speech": 0.9}):
            self.assertEqual(choose_route("Thank you for watching.", stats)[0], "lips")
            self.assertEqual(choose_route("Thank you for watching.", stats, "voice")[0], "none")

    def test_silent_mode_never_uses_background_speech(self):
        self.assertEqual(choose_route("A voice from the television.", {
            "avg_logprob": -0.1, "no_speech": 0.01}, "silent")[0], "lips")


class AppTests(unittest.TestCase):
    def setUp(self):
        self.app = App.__new__(App)
        self.app.cfg = dict(DEFAULTS, save_history=False)
        self.app.input_mode = "auto"
        self.app.session = 7
        self.app.busy = True
        self.app.recording = False
        self.app.closing = False
        self.app.last_text = ""
        self.app.events = queue.Queue()
        self.app.overlay = Mock()
        self.app.camera = Mock()
        self.app.hotkey = Mock()
        self.app.worker = Mock()
        self.app.whisper = Mock()
        self.app.reader = Mock()
        self.app.cleaner = Mock(mode="basic", last_stats={})
        self.app.wake_stats = {}

    @patch("dictate.paste.insert")
    def test_escape_during_decode_discards_result(self, insert):
        self.app.on_cancel("esc")
        self.app.on_done(7, "A cancelled result.", {"_t_up": time.perf_counter()})
        insert.assert_not_called()
        self.assertFalse(self.app.busy)

    @patch("dictate.paste.insert")
    def test_shutdown_discards_pending_result(self, insert):
        self.app.closing = True
        self.app.on_done(7, "A late result.", {"_t_up": time.perf_counter()})
        insert.assert_not_called()

    def test_busy_start_cannot_queue_another_take(self):
        self.app.on_start()
        self.app.camera.start.assert_not_called()
        self.app.worker.submit.assert_not_called()
        self.app.hotkey.reset.assert_called_once()

    def test_no_microphone_in_voice_mode_does_not_invent_lip_text(self):
        self.app.input_mode = "voice"
        info = {}
        self.assertEqual(self.app.route(None, info), ("none", ""))

    @patch("dictate.lip_sync", return_value=-0.4)
    def test_quiet_speech_is_decoded_and_good_transcript_survives_low_sync(self, sync):
        self.app.whisper.transcribe.return_value = ("Keep these words.", {
            "avg_logprob": -0.3, "no_speech": 0.02})
        audio = np.full(16000, 0.001, np.float32)
        self.assertEqual(self.app.route((audio, 0, []), {}), ("voice", "Keep these words."))
        self.app.whisper.transcribe.assert_called_once()

    def test_voice_error_can_fall_back_to_silent_reading(self):
        self.app.whisper.transcribe.side_effect = RuntimeError("decoder unavailable")
        info = {}
        result = self.app.route((np.ones(16000, np.float32), 0, []), info)
        self.assertEqual(result, ("lips", ""))
        self.assertIn("decoder unavailable", info["voice_error"])

    @patch("dictate.lip_sync", return_value=0.0)
    def test_quiet_take_reads_lips_beside_whisper_once(self, sync):
        from concurrent.futures import ThreadPoolExecutor
        self.app.side = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.app.side.shutdown)
        self.app.whisper.transcribe.return_value = ("So, so.", {"avg_logprob": -1.1, "no_speech": 0.5})
        self.app.reader.read.return_value = ([("SEE YOU SOON", 0.0)], {})
        self.app.cleaner.return_value = "See you soon."
        audio = np.zeros(16000, np.float32)
        self.app.process([1], [1], [1], 2, time.perf_counter(), sound=(audio, 0, []), sid=7)
        _, _, text, info = self.app.events.get_nowait()
        self.assertEqual(text, "See you soon.")
        self.assertTrue(info.get("lips_early"))
        self.app.reader.read.assert_called_once()

    @patch("dictate.lip_sync", return_value=0.0)
    def test_talking_does_not_start_lips_early(self, sync):
        self.app.side = Mock()
        self.app.whisper.transcribe.return_value = ("Send it today.", {"avg_logprob": -0.2, "no_speech": 0.01})
        self.app.cleaner.polish.return_value = "Send it today."
        t = np.arange(16000, dtype=np.float32) / 16000
        bursts = (np.floor(t * 4) % 3 != 2)  # talking with short pauses, like speech
        audio = (0.3 * np.sin(2 * np.pi * 220 * t) * bursts + 0.0005).astype(np.float32)
        self.app.process([1], [1], [1], 1, time.perf_counter(), sound=(audio, 0, []), sid=7)
        _, _, text, info = self.app.events.get_nowait()
        self.assertEqual(text, "Send it today.")
        self.app.side.submit.assert_not_called()
        self.app.reader.read.assert_not_called()

    @patch("dictate.paste.insert")
    def test_open_notepad_takes_the_dictation_without_pasting(self, insert):
        from collections import deque
        self.app.recent = deque(maxlen=30)
        self.app.send_out = Mock()
        self.app.overlay.notes_has_keyboard.return_value = True
        self.app.on_done(7, "Into the pad.", {"_t_up": time.perf_counter()})
        self.app.overlay.notes_insert.assert_called_once_with("Into the pad.")
        insert.assert_not_called()
        self.app.overlay.notes_refresh.assert_called_once()

    def test_camera_failure_preserves_usable_audio(self):
        self.app.route = Mock(return_value=("voice+lips", "Keep my speech."))
        self.app.reader.read.side_effect = RuntimeError("camera failed")
        self.app.cleaner.fuse.return_value = "Keep my speech."
        self.app.process([], [], [], 2, time.perf_counter(), sid=7)
        event, sid, text, info = self.app.events.get_nowait()
        self.assertEqual((event, sid, text), ("done", 7, "Keep my speech."))
        self.app.cleaner.fuse.assert_called_once_with("Keep my speech.", [], "")
        self.assertIn("camera failed", info["lip_error"])

    def test_capture_limit_stops_even_when_camera_has_no_frames(self):
        self.app.recording = True
        self.app.recorded_at = time.perf_counter() - 25
        self.app.camera.face_seen_recently.return_value = None
        self.app.root = Mock()
        self.app.on_stop = Mock()
        with patch("dictate.runstate.stop_requested", return_value=False):
            self.app.tick()
        self.app.on_stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
