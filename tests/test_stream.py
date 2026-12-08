"""Talking takes: voice-first switching, long takes, and transcribing in pieces (8 Dec)."""
import os
import queue
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sd.config import DEFAULTS
from sd.mic import Mic
from sd.stream import RATE, Streamer, find_cut, quietest
from sd.voice import Whisper
from dictate import App


def talk(seconds, pauses=(), level=0.05):
    """A voice-like signal with silent gaps at the given (start, end) seconds."""
    t = np.arange(int(seconds * RATE), dtype=np.float32) / RATE
    audio = (level * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    for a, b in pauses:
        audio[int(a * RATE):int(b * RATE)] = 0.00002
    return audio


class FakeMic:
    """Stands in for Mic while recording: the take grows as the test feeds it."""

    def __init__(self, audio):
        self.audio = audio
        self.n = 0

    def samples(self):
        return self.n

    def slice(self, a, b):
        return self.audio[a:min(b, self.n)].copy()


class CutTests(unittest.TestCase):
    def test_cut_lands_in_the_pause(self):
        audio = talk(6, pauses=[(3.0, 3.6)])
        k = find_cut(audio)
        self.assertIsNotNone(k)
        self.assertTrue(3.0 * RATE <= k <= 3.6 * RATE, k / RATE)

    def test_no_cut_inside_continuous_talking(self):
        self.assertIsNone(find_cut(talk(6)))
        self.assertIsNotNone(quietest(talk(6)))  # the forced cut still has a place to go

    def test_too_short_has_no_cut(self):
        self.assertIsNone(find_cut(np.zeros(100, np.float32)))


class StreamerTests(unittest.TestCase):
    def setUp(self):
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.pool.shutdown)
        self.whisper = Mock()
        self.calls = []

        def transcribe(audio, words, prior=""):
            self.calls.append((round(audio.size / RATE, 1), prior))
            n = len(self.calls)
            return f"Piece {n}.", {"whisper_ms": 100, "avg_logprob": -0.2 * n, "no_speech": 0.1,
                                   "no_speech_max": 0.1 * n, "speech_seconds": 1.0, "tokens": 10}

        self.whisper.transcribe.side_effect = transcribe

    def test_pieces_cut_at_pauses_and_join_in_order(self):
        audio = talk(30, pauses=[(9.0, 9.5), (19.0, 19.5)])
        mic = FakeMic(audio)
        s = Streamer(self.whisper, ["Acme"], self.pool, min_s=8, max_s=24)
        handed = 0
        for step in range(1, 151):  # 200 ms ticks over 30 s
            mic.n = min(audio.size, int(step * 0.2 * RATE))
            handed += s.poll(mic)
        self.assertEqual(handed, 2)
        text, stats = s.finish(audio[s.cut:])
        self.assertEqual(text, "Piece 1. Piece 2. Piece 3.")
        self.assertEqual(stats["pieces"], 3)
        # each piece is prompted with the text before it
        self.assertEqual([p for _, p in self.calls], ["", "Piece 1.", "Piece 1. Piece 2."])
        # cuts landed in the pauses, so the first piece is about 9.25 s long
        self.assertAlmostEqual(self.calls[0][0], 9.2, delta=0.4)
        self.assertEqual(stats["no_speech"], 0.1)
        self.assertAlmostEqual(stats["avg_logprob"], -0.4)
        self.assertEqual(stats["no_speech_max"], 0.3)

    def test_no_pause_forces_a_cut_by_max_seconds(self):
        audio = talk(30)
        mic = FakeMic(audio)
        s = Streamer(self.whisper, [], self.pool, min_s=8, max_s=24)
        for step in range(1, 151):
            mic.n = min(audio.size, int(step * 0.2 * RATE))
            s.poll(mic)
        self.assertEqual(len(s.futures), 1)
        self.assertLessEqual(s.cut, 24 * RATE)
        s.finish(audio[s.cut:])

    def test_short_take_hands_off_nothing(self):
        mic = FakeMic(talk(6, pauses=[(3, 3.5)]))
        mic.n = mic.audio.size
        s = Streamer(self.whisper, [], self.pool)
        self.assertFalse(s.poll(mic))
        self.assertEqual(s.futures, [])

    def test_discard_stops_handing_off(self):
        mic = FakeMic(talk(20, pauses=[(9, 9.5)]))
        mic.n = mic.audio.size
        s = Streamer(self.whisper, [], self.pool)
        s.discard()
        self.assertFalse(s.poll(mic))


class MicHearsYouTests(unittest.TestCase):
    def mic(self):
        mic = Mic(voice_rms=0.004, confirm_s=0.3, window_s=0.8)
        mic._rate = RATE
        mic._accepting = True
        return mic

    def feed(self, mic, level, blocks, t0=100.0):
        for i in range(blocks):  # 20 ms blocks
            with patch("sd.mic.time.perf_counter", return_value=t0 + i * 0.02):
                mic._callback(np.full((320, 1), level, np.float32), 320,
                              SimpleNamespace(currentTime=1, inputBufferAdcTime=0.99), SimpleNamespace())

    def test_talking_is_confirmed_after_300_ms(self):
        mic = self.mic()
        self.feed(mic, 0.02, 14)
        self.assertIsNone(mic.heard_at)
        self.feed(mic, 0.02, 2, t0=100.28)
        self.assertIsNotNone(mic.heard_at)

    def test_mouthing_and_whispers_are_not_talking(self):
        mic = self.mic()
        self.feed(mic, 0.0016, 100)  # the loudest silent take on 7 Dec
        self.assertIsNone(mic.heard_at)

    def test_a_click_is_not_talking(self):
        mic = self.mic()
        self.feed(mic, 0.3, 3)
        self.feed(mic, 0.0001, 60, t0=100.06)
        self.assertIsNone(mic.heard_at)

    def test_slice_reads_across_chunks_while_recording(self):
        mic = self.mic()
        mic._chunks, mic._offsets, mic._n = [], [], 0
        audio = np.arange(1000, dtype=np.float32)
        for i in range(0, 1000, 160):
            block = audio[i:i + 160]
            mic._callback(block[:, None], block.size,
                          SimpleNamespace(currentTime=1, inputBufferAdcTime=0.99), SimpleNamespace())
        self.assertEqual(mic.samples(), 1000)
        np.testing.assert_array_equal(mic.slice(150, 330), audio[150:330])
        np.testing.assert_array_equal(mic.slice(0, 1000), audio)
        self.assertEqual(mic.slice(500, 500).size, 0)


class WhisperPromptTests(unittest.TestCase):
    def test_prior_text_joins_the_prompt_and_no_speech_is_weighted(self):
        whisper = Whisper()
        segs = [SimpleNamespace(text=" One.", tokens=[1] * 30, avg_logprob=-0.2, no_speech_prob=0.02),
                SimpleNamespace(text=" Two.", tokens=[1] * 3, avg_logprob=-0.5, no_speech_prob=0.6)]
        model = Mock()
        model.transcribe.return_value = (iter(segs), SimpleNamespace(duration_after_vad=5.0))
        whisper._model = model
        text, stats = whisper.transcribe(talk(2), ["Acme"], prior="We said this before.")
        self.assertEqual(text, "One. Two.")
        self.assertEqual(model.transcribe.call_args.kwargs["initial_prompt"], "Acme. We said this before.")
        self.assertAlmostEqual(stats["no_speech"], (0.02 * 30 + 0.6 * 3) / 33, places=3)
        self.assertEqual(stats["no_speech_max"], 0.6)
        self.assertEqual(stats["tokens"], 33)


class AppVoiceFirstTests(unittest.TestCase):
    def setUp(self):
        self.app = App.__new__(App)
        self.app.cfg = dict(DEFAULTS, save_history=False)
        self.app.input_mode = "auto"
        self.app.session = 3
        self.app.recording = True
        self.app.busy = False
        self.app.closing = False
        self.app.last_text = ""
        self.app.events = queue.Queue()
        self.app.overlay = Mock(locked=False)
        self.app.camera = Mock()
        self.app.camera.face_seen_recently.return_value = True
        self.app.camera.head_turn_recently.return_value = 0.0
        self.app.hotkey = Mock()
        self.app.whisper = Mock()
        self.app.reader = Mock()
        self.app.cleaner = Mock(mode="basic", last_stats={})
        self.app.preview = Mock()
        self.app.preview_on = False
        self.app.mic = Mock(heard_at=None)
        self.app.mic.samples.return_value = 0
        self.app.stream_exec = Mock()
        self.app.take_source = None
        self.app.streamer = None
        self.app.watch_word = "Listening"
        self.app.recorded_at = time.perf_counter()
        self.app.on_stop = Mock()

    def test_hearing_you_turns_the_camera_off_and_starts_pieces(self):
        self.app.mic.heard_at = time.perf_counter()
        self.app.follow_take()
        self.assertEqual(self.app.take_source, "voice")
        self.app.camera.stop.assert_called_once()
        self.app.preview.start.assert_not_called()
        self.assertIsInstance(self.app.streamer, Streamer)
        self.assertEqual(self.app.input_source(), "voice")

    def test_camera_view_waits_until_it_is_clearly_not_talking(self):
        self.app.follow_take()
        self.app.preview.start.assert_not_called()
        self.app.recorded_at -= 1.0
        self.app.follow_take()
        self.app.preview.start.assert_called_once()
        self.assertEqual(self.app.watch_word, "Watching")

    def test_talking_runs_past_the_old_20_seconds(self):
        self.app.take_source = "voice"
        self.app.recorded_at -= 25
        self.app.follow_take()
        self.app.on_stop.assert_not_called()
        self.app.recorded_at -= 280
        self.app.follow_take()
        self.app.on_stop.assert_called_once()

    def test_mouthing_still_stops_at_max_seconds(self):
        self.app.recorded_at -= 21
        self.app.follow_take()
        self.app.on_stop.assert_called_once()

    @patch("dictate.lip_sync")
    def test_talking_take_never_falls_back_to_lips(self, sync):
        self.app.whisper.transcribe.return_value = ("Maybe this.", {"avg_logprob": -0.9, "no_speech": 0.5})
        info = {}
        mode, heard = self.app.route((talk(3), 0, [], None), info)
        self.assertEqual((mode, heard), ("voice", "Maybe this."))
        sync.assert_not_called()
        self.assertEqual(info["source"], "voice")
        self.app.whisper.transcribe.return_value = ("", {"avg_logprob": None, "no_speech": None})
        self.assertEqual(self.app.route((talk(3), 0, [], None), {})[0], "none")

    def test_streamed_take_only_decodes_the_rest_on_let_go(self):
        streamer = Mock(futures=[Mock()], cut=8 * RATE)
        streamer.finish.return_value = ("All of it.", {"avg_logprob": -0.2, "no_speech": 0.05, "pieces": 2})
        audio = talk(12)
        mode, heard = self.app.route((audio, 0, [], streamer), {})
        self.assertEqual((mode, heard), ("voice", "All of it."))
        self.assertEqual(streamer.finish.call_args.args[0].size, 4 * RATE)
        self.app.whisper.transcribe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
