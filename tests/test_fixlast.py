"""Fix last: saving real takes as training data, the shortcut, and how the app uses them.
No windows open and no keys are pressed."""
from collections import deque
import json
import os
import queue
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from dictate import App
from sd.config import DEFAULTS
from sd.fixlast import count_fixes, parse_keys, save_fix, tidy
from train_finetune import load_items, split


def crops(n=30, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (n, 96, 96), dtype=np.uint8)


class SaveFixTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.clips = os.path.join(self.dir.name, "clips")
        self.fixes = os.path.join(self.dir.name, "fixes.jsonl")

    def tearDown(self):
        self.dir.cleanup()

    def save(self, take, said):
        return save_fix(take, said, clips=self.clips, fixes=self.fixes)

    def test_saves_the_crops_and_what_you_said(self):
        c = crops()
        rec = self.save({"text": "Lets meet at noon.", "crops": c, "guesses": ["LETS MEET AT NOON"] * 7,
                         "mode": "lips", "head_turn": 0.04, "seconds": 1.9}, "  Let's meet\nat noon. ")
        self.assertEqual(rec["text"], "Let's meet at noon.")
        self.assertEqual(rec["pasted"], "Lets meet at noon.")
        self.assertTrue(rec["changed"])
        self.assertEqual(rec["source"], "dictation")
        self.assertEqual(len(rec["guesses"]), 5)
        self.assertEqual(rec["frames"], 30)
        np.testing.assert_array_equal(np.load(os.path.join(self.clips, rec["id"] + ".npz"))["crops"], c)
        with open(self.fixes, encoding="utf-8") as f:
            self.assertEqual(json.loads(f.readline())["id"], rec["id"])
        self.assertEqual(count_fixes(self.fixes), 1)

    def test_a_correct_take_can_be_kept_unchanged(self):
        rec = self.save({"text": "Sounds good.", "crops": crops()}, "Sounds good.")
        self.assertFalse(rec["changed"])

    def test_refuses_empty_text_or_no_lip_video(self):
        with self.assertRaises(ValueError):
            self.save({"text": "Hi.", "crops": crops()}, "   ")
        with self.assertRaises(ValueError):
            self.save({"text": "Hi.", "crops": None}, "Hi there.")
        with self.assertRaises(ValueError):
            self.save({"text": "Hi.", "crops": np.zeros((5, 88, 88), np.uint8)}, "Hi there.")
        self.assertEqual(count_fixes(self.fixes), 0)

    def test_tidy(self):
        self.assertEqual(tidy(" a\n b\t c "), "a b c")
        self.assertEqual(tidy(None), "")


class ShortcutTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_keys(["ctrl", "alt", "f"]), (0x3, ord("F")))
        self.assertEqual(parse_keys(["Win", "Shift", "F9"]), (0xC, 0x78))
        self.assertEqual(parse_keys(["ctrl", "alt", "backspace"]), (0x3, 0x08))

    def test_needs_a_modifier_and_a_key(self):
        for bad in (["f"], ["ctrl", "alt"], ["ctrl", "hyper", "f"]):
            with self.assertRaises(ValueError):
                parse_keys(bad)


class FineTuneDataTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        d = self.dir.name
        self.clips, self.labels, self.fixes = os.path.join(d, "clips"), os.path.join(d, "l.jsonl"), os.path.join(d, "f.jsonl")
        os.makedirs(self.clips)
        self.write(self.labels, [f"Scripted sentence number {w}." for w in
                                 "one two three four five six seven eight nine ten eleven twelve".split()])

    def tearDown(self):
        self.dir.cleanup()

    def write(self, path, texts, prefix="s"):
        with open(path, "a", encoding="utf-8") as f:
            for i, t in enumerate(texts):
                cid = f"{prefix}{i}"
                np.savez_compressed(os.path.join(self.clips, cid + ".npz"), crops=crops(4, i))
                f.write(json.dumps({"id": cid, "text": t}) + "\n")

    def load(self):
        return load_items(self.labels, self.fixes, self.clips)

    def test_adding_real_takes_never_moves_a_scripted_sentence(self):
        before = self.load()[0]
        test_before = {it["ref"] for it in split(before)[1]}
        self.write(self.fixes, [f"Real take {w} from today." for w in "alpha bravo charlie delta echo".split()], "fix-")
        after, _ = self.load()
        test_after = {it["ref"] for it in split(after)[1] if not it["real"]}
        self.assertEqual(test_before, test_after)
        self.assertEqual(sum(it["real"] for it in after), 5)

    def test_numbers_as_digits_and_missing_clips_are_skipped(self):
        self.write(self.fixes, ["Call me at 5.", "Call me at five."], "fix-")
        with open(self.fixes, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": "gone", "text": "No clip for this one."}) + "\n")
        items, skipped = self.load()
        self.assertEqual(skipped, 2)
        self.assertIn("CALL ME AT FIVE", [it["ref"] for it in items if it["real"]])

    def test_no_fixes_file_is_fine(self):
        items, skipped = self.load()
        self.assertEqual((len(items), skipped), (12, 0))
        self.assertFalse(any(it["real"] for it in items))


class AppFixTests(unittest.TestCase):
    def setUp(self):
        self.app = App.__new__(App)
        self.app.cfg = dict(DEFAULTS, save_history=False)
        self.app.input_mode = "auto"
        self.app.session = 7
        self.app.busy = True
        self.app.recording = False
        self.app.closing = False
        self.app.last_text = ""
        self.app.last_take = None
        self.app.recent = deque(maxlen=12)
        self.app.fixbox = None
        self.app.events = queue.Queue()
        self.app.overlay = Mock(S=1.0)
        self.app.camera = Mock()
        self.app.hotkey = Mock()
        self.app.root = Mock()

    def done(self, text, sid=7, with_crops=True):
        info = {"_t_up": time.perf_counter(), "mode": "lips", "guesses": ["A", "B"], "head_turn": 0.1,
                "seconds": 2.0}
        if with_crops:
            info["_crops"] = crops()
        with patch("dictate.paste.insert"):
            self.app.on_done(sid, text, info)
        return info

    def test_crops_are_kept_for_fixing_but_never_logged(self):
        info = self.done("See you then.")
        self.assertNotIn("_crops", info)
        self.assertEqual(self.app.last_take["text"], "See you then.")
        self.assertEqual(self.app.last_take["crops"].shape, (30, 96, 96))

    def test_a_cancelled_result_is_not_the_last_take(self):
        self.done("Cancelled one.", sid=6)
        self.assertIsNone(self.app.last_take)

    @patch("dictate.FixBox")
    def test_fix_opens_the_box_for_a_lip_take(self, box):
        self.done("See you then.")
        self.app.on_fix()
        box.assert_called_once()
        self.assertIs(box.call_args[0][1], self.app.last_take)

    @patch("dictate.FixBox")
    def test_fix_explains_instead_of_opening(self, box):
        self.app.busy = False
        self.app.on_fix()
        self.app.overlay.show.assert_called_with("quiet", "Nothing to fix yet", 1400)
        self.done("Spoken aloud.", with_crops=False)
        self.app.on_fix()
        self.app.overlay.show.assert_called_with("quiet", "No lip video in that take", 1600)
        self.app.busy = True
        self.app.on_fix()
        self.app.overlay.show.assert_called_with("quiet", "Wait for the paste", 1400)
        box.assert_not_called()

    @patch("dictate.FixBox")
    def test_fix_drops_the_take_ctrl_alt_started(self, box):
        self.done("See you then.")
        self.app.recording = True
        self.app.mic = None
        self.app.preview = None
        self.app.on_fix()
        self.app.hotkey.reset.assert_called_once()
        self.app.camera.stop.assert_called_once()
        self.assertFalse(self.app.recording)
        box.assert_called_once()

    @patch("dictate.count_fixes", return_value=3)
    @patch("dictate.save_fix")
    def test_saving_updates_the_context_and_blocks_a_duplicate(self, save, _count):
        self.done("Lets meet at noon.")
        self.app.last_text = "Earlier text. Lets meet at noon."
        save.return_value = {"id": "fix-1", "text": "Let's meet at noon.", "pasted": "Lets meet at noon."}
        self.app.on_fixed("Let's meet at noon.")
        self.assertEqual(self.app.last_text, "Earlier text. Let's meet at noon.")
        self.app.overlay.show.assert_called_with("pasted", "Saved to teach from (3 so far)", 2200)
        with patch("dictate.FixBox") as box:
            self.app.on_fix()
            box.assert_not_called()
        self.app.overlay.show.assert_called_with("quiet", "Already saved", 1400)


class RecentHistoryTests(unittest.TestCase):
    def test_recent_reads_pasted_text_newest_first(self):
        import dictate
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "history.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"at": "2026-12-04 13:34:14", "text": "Older."}) + chr(10))
                f.write("not json" + chr(10))
                f.write(json.dumps({"at": "2026-12-04 13:35:00", "text": ""}) + chr(10))
                f.write(json.dumps({"at": "2026-12-04 13:36:00", "fix": "x", "said": "Fixed."}) + chr(10))
                f.write(json.dumps({"at": "2026-12-04 13:37:16", "text": "Newer."}) + chr(10))
            with patch.object(dictate, "HISTORY", path):
                got = [t for t, _ in dictate.App.load_recent()]
        self.assertEqual(got, ["Newer.", "Older."])


if __name__ == "__main__":
    unittest.main()
