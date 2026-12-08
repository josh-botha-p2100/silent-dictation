"""The capsule: pasted text fits, the listening bars and icons draw, and the mic/camera icon
switches without flicker. Runs headless: the window and Tk clock are stand-ins."""
import unittest
from unittest.mock import patch

from sd import pill
from sd.pill import DONE_MAX, SIZES, Renderer


class FakeWindow:
    hwnd = None

    def __init__(self, *a):
        self.frames = 0
        self.click = False

    def clickable(self, on):
        self.click = on

    def update(self, img):
        self.frames += 1

    def keep_on_top(self):
        pass

    def close(self):
        pass


class FakeRoot:
    def after(self, ms, fn=None):
        return None

    def after_cancel(self, job):
        pass


class RendererTests(unittest.TestCase):
    def setUp(self):
        self.r = Renderer(1.25)

    def test_short_text_is_kept_whole(self):
        self.assertEqual(self.r.fit("  How can we   make this better? "), "How can we make this better?")

    def test_long_text_is_cut_at_a_word_with_an_ellipsis(self):
        text = "Can you send Sam the updated board pack before the meeting on Thursday afternoon please"
        out = self.r.fit(text)
        self.assertTrue(out.endswith("…"))
        self.assertTrue(text.startswith(out[:-1]))
        self.assertEqual(out[:-1], out[:-1].rstrip())
        self.assertLessEqual(self.r.done_width(out), DONE_MAX)

    def test_one_enormous_word_still_fits(self):
        out = self.r.fit("x" * 400)
        self.assertLessEqual(self.r.text_px(out), (DONE_MAX - 58) * self.r.S)

    def test_done_width_grows_with_text_within_bounds(self):
        short, longer = self.r.done_width("Hi"), self.r.done_width("A somewhat longer pasted sentence")
        self.assertEqual(short, SIZES["done"][0])
        self.assertGreater(longer, short)
        self.assertLessEqual(self.r.done_width(self.r.fit("word " * 200)), DONE_MAX)

    def test_every_state_renders_at_canvas_size(self):
        cases = [("listen", dict(hist=[0.1, 0.5, 0.9], voice=0.0)), ("listen", dict(hist=[], voice=1.0)),
                 ("listen", dict(voice=0.5)), ("starting", {}), ("think", {}), ("warn", {}), ("note", {})]
        for state, kw in cases:
            w, h = SIZES[state]
            img = self.r.render(state, w, h, 1.0, 1.0, 0.7, 0.4, "Face the camera", 1.0, True, **kw)
            self.assertEqual(img.size, (self.r.W, self.r.H), state)
            self.assertGreater(img.getchannel("A").getextrema()[1], 0, state)
        word = self.r.fit("How can we make this more accurate?")
        img = self.r.render("done", self.r.done_width(word), 40, 1.0, 1.0, 0.0, word=word)
        self.assertEqual(img.size, (self.r.W, self.r.H))

    def test_quiet_mouthing_is_lifted(self):
        self.assertGreater(Renderer.boost(0.1), 0.2)
        self.assertEqual(Renderer.boost(0.0), 0.0)
        self.assertEqual(Renderer.boost(1.0), 1.0)
        self.assertEqual(Renderer.boost(2.0), 1.0)


class PillTests(unittest.TestCase):
    def setUp(self):
        self.now = [100.0]
        patches = [patch.object(pill, "LayeredWindow", FakeWindow),
                   patch.object(pill, "animations_on", lambda: True),
                   patch.object(pill.time, "perf_counter", lambda: self.now[0])]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.p = pill.Pill(FakeRoot(), None, 1.0)
        self.source = "lips"
        self.p.source_fn = lambda: self.source
        self.p.level_fn = lambda: 0.5

    def run_for(self, seconds, step=0.025):
        for _ in range(int(round(seconds / step))):
            self.now[0] += step
            self.p._frame()

    def test_pasted_capsule_is_sized_to_the_text(self):
        self.p.show("pasted", "How can we make this more accurate?", 2000)
        self.assertEqual(self.p.word, "How can we make this more accurate?")
        self.assertEqual(self.p.tw.b, self.p.r.done_width(self.p.word))

    def test_history_is_sampled_on_the_clock(self):
        self.p.show("starting")
        self.p.show("watching")
        self.run_for(0.4)
        self.assertGreaterEqual(len(self.p.hist), 9)
        self.assertLessEqual(len(self.p.hist), 16)

    def test_mic_icon_needs_sustained_voice_and_survives_short_pauses(self):
        self.p.show("starting")
        self.p.show("watching")
        self.source = "voice"
        self.run_for(0.1)
        self.assertFalse(self.p.voice_on)  # a lip smack is not speech
        self.run_for(0.2)
        self.assertTrue(self.p.voice_on)
        self.source = "lips"
        self.run_for(0.6)  # a pause between words
        self.assertTrue(self.p.voice_on)
        self.run_for(0.8)
        self.assertFalse(self.p.voice_on)
        self.run_for(0.5)
        self.assertLess(self.p.voice, 0.05)

    def test_voice_only_mode_starts_on_the_mic(self):
        self.source = "voice"
        self.p.show("starting")
        self.assertTrue(self.p.voice_on)
        self.assertEqual(self.p.voice, 1.0)


class PointerTests(PillTests):
    """Hover, click and the recent list, with a fake pointer instead of the real mouse."""

    def setUp(self):
        super().setUp()
        self.acts = []
        self.p.on_action = lambda name, data=None: self.acts.append((name, data))
        self.point = (0, 0)
        p = patch.object(pill, "cursor", lambda: self.point)
        p.start()
        self.addCleanup(p.stop)

    def point_at(self, rect=None):
        x0, y0, x1, y1 = rect or self.p.r.box(self.p.tw.value(self.now[0]), self.p.th.value(self.now[0]))
        self.point = (self.p.x + (x0 + x1) / 2, self.p.y + (y0 + y1) / 2)

    def settle(self):
        self.run_for(0.6)

    def test_hover_opens_and_leaving_folds_it(self):
        self.point_at()
        self.p._pointer()
        self.assertEqual(self.p.state, "hover")
        self.assertTrue(self.p.win.click)  # clickable only while the pointer is over it
        self.settle()
        self.point = (self.p.x - 500, self.p.y - 500)
        self.p._pointer()
        self.assertEqual(self.p.state, "hover")  # a short slip off the edge keeps it open
        self.now[0] += 0.5
        self.p._pointer()
        self.assertEqual(self.p.state, "idle")
        self.assertFalse(self.p.win.click)

    def test_clicking_the_open_capsule_opens_the_text_box_and_record_starts_a_take(self):
        self.point_at()
        self.p._pointer()
        self.settle()
        x0, y0, x1, y1 = self.p.r.box(*self.p.r.size("hover"))
        with patch.object(self.p, "_toggle_notes") as toggle:
            self.p._click(x0 + 20, (y0 + y1) / 2)  # on the eyes and hint
        toggle.assert_called_once()
        self.assertEqual(self.acts, [])
        bx0, by0, bx1, by1 = self.p.r.buttons("hover", *self.p.r.size("hover"))["start"]
        self.assertGreater(bx0, (x0 + x1) / 2)  # the record button is at the right end
        self.p._click((bx0 + bx1) / 2, (by0 + by1) / 2)
        self.assertEqual(self.acts, [("start", None)])

    def test_hands_free_take_shows_cancel_and_stop(self):
        self.p.locked = True
        self.p.show("starting")
        self.p.show("watching")
        self.settle()
        btns = self.p.r.buttons("listen", *pill.SIZES["listen"], controls=True)
        for name in ("stop", "cancel"):
            x0, y0, x1, y1 = btns[name]
            self.p._click((x0 + x1) / 2, (y0 + y1) / 2)
        self.assertEqual(self.acts, [("stop", None), ("cancel", None)])

    def test_no_controls_during_a_held_take_until_hover(self):
        self.p.show("starting")
        self.p.show("watching")
        self.assertFalse(self.p._controls())
        self.p.hover = True
        self.assertTrue(self.p._controls())

    def test_bubble_splits_off_and_opens_the_notepad(self):
        shown = []

        class FakeNotepad:
            def __init__(self, root, scale, recent_fn=None, on_close=None, light=True, **kw):
                self.S, self.visible, self.on_close, self.light = scale, False, on_close, light
                self.recent = recent_fn

            def show(self, right, bottom, area=None):
                self.visible = True
                shown.append((right, bottom))

            def hide(self):
                self.visible = False
                self.on_close()

            def hwnd(self):
                return None

            def has_keyboard(self):
                return self.visible

        self.p.recent_fn = lambda: [("First thing.", 50.0)]
        self.point_at()
        self.p._pointer()
        self.settle()
        self.assertAlmostEqual(self.p.split.value(self.now[0]), 1.0)
        w, h = self.p.r.size("hover")
        btns = self.p.r.buttons("hover", w, h, split=1.0)
        x0, y0, x1, y1 = btns["notes"]
        self.assertGreater(x0, self.p.r.box(w, h)[2])  # parted: to the right of the capsule
        with patch("sd.notepad.Notepad", FakeNotepad):
            self.p._click((x0 + x1) / 2, (y0 + y1) / 2)
        self.assertTrue(self.p.notes_open)
        self.assertEqual(len(shown), 1)
        self.assertTrue(self.p.notes_has_keyboard())
        self.point = (self.p.x - 500, self.p.y - 500)  # leaving keeps it open while the notepad is up
        self.p._pointer()
        self.now[0] += 1.0
        self.p._pointer()
        self.assertEqual(self.p.state, "hover")
        self.p._click((x0 + x1) / 2, (y0 + y1) / 2)  # the bubble again closes it
        self.assertFalse(self.p.notes_open)
        self.assertEqual(self.p.state, "idle")

    def test_bubble_starts_inside_the_capsule(self):
        r = self.p.r
        w, h = r.size("hover")
        x0, y0, x1, y1 = r.box(w, h)
        (bx0, _, bx1, _), _ = r.bubble(w, h, 0.02)
        self.assertLess((bx0 + bx1) / 2, x1)  # it grows out of the capsule's right end
        self.assertGreater(bx0, x0)
        self.assertIsNone(r.bubble(w, h, 0.0))
        for split in (0.3, 0.7, 1.0):
            img = r.render("hover", w, h, 1.0, 1.0, 0.0, split=split)
            self.assertEqual(img.size, (r.W, r.H))


if __name__ == "__main__":
    unittest.main()


class CharacterTests(PillTests):
    """8 Dec: the capsule follows Windows light/dark, can shrink and thin out, and has eyes."""

    def test_follows_windows_dark_mode_and_switches_live(self):
        with patch.object(pill, "windows_light", return_value=False):
            p = pill.Pill(FakeRoot(), None, 1.0)
        self.assertEqual((p.tone, p.tone_target), (0.0, 0.0))
        with patch.object(pill, "windows_light", return_value=True):
            self.assertTrue(p._follow_theme())
        self.assertEqual(p.tone_target, 1.0)
        img_dark = Renderer(1.0).render("idle", *SIZES["idle"], 1.0, 0.0, 0.0, tone=0.0)
        img_light = Renderer(1.0).render("idle", *SIZES["idle"], 1.0, 0.0, 0.0, tone=1.0)
        self.assertNotEqual(img_dark.tobytes(), img_light.tobytes())

    def test_backdrop_mode_ignores_the_windows_setting(self):
        with patch.object(pill, "windows_light", return_value=False):
            p = pill.Pill(FakeRoot(), None, 1.0, tone_mode="backdrop")
            self.assertFalse(p._follow_theme())
        self.assertEqual(p.tone_target, 1.0)

    def test_size_and_opacity(self):
        with patch.object(pill, "windows_light", return_value=False):
            small = pill.Pill(FakeRoot(), None, 1.0, size=0.88, opacity=0.6)
        # the capsule is 0.88 of the display scale (which follows the real monitor); the notepad keeps it
        self.assertAlmostEqual(small.r.S, small.S * 0.88)
        r = Renderer(1.0)
        solid = r.render("idle", *SIZES["idle"], 1.0, 0.0, 0.0, tone=0.0).getchannel("A").getextrema()[1]
        r.opacity = 0.6
        thin = r.render("idle", *SIZES["idle"], 1.0, 0.0, 0.0, tone=0.0).getchannel("A").getextrema()[1]
        self.assertLess(thin, solid)

    def test_eyes_draw_blink_and_look(self):
        r = Renderer(1.25)
        args = ("idle", *SIZES["idle"], 1.0, 0.0, 0.0)
        r.eyes = False
        plain = r.render(*args, tone=0.0).tobytes()
        r.eyes = True
        open_ = r.render(*args, tone=0.0).tobytes()
        self.assertNotEqual(plain, open_)
        r.blink = 1.0
        shut = r.render(*args, tone=0.0).tobytes()
        self.assertNotEqual(open_, shut)
        r.blink, r.gaze = 0.0, (1.3, 0.0)
        looking = r.render(*args, tone=0.0).tobytes()
        self.assertNotEqual(open_, looking)
        r.render("hover", *r.size("hover"), 1.0, 1.0, 0.0, tone=0.0)  # draws with the hint and record

    def test_blinks_only_while_idle_and_then_rests(self):
        self.p.blink_next = self.now[0]
        self.assertTrue(self.p._maybe_blink(self.now[0]))
        self.assertGreater(self.p.blink_next, self.now[0] + 0.3)
        self.p.show("starting")
        self.p.blink_next = self.now[0]
        self.assertFalse(self.p._maybe_blink(self.now[0]))

    def test_eyes_follow_the_pointer_in_small_steps(self):
        cx = self.p.x + self.p.r.W / 2
        self.assertTrue(self.p._look_at(cx + 1000, self.p.y - 1000))
        self.assertEqual(self.p.gaze_target, (1.25, -1.0))
        self.assertFalse(self.p._look_at(cx + 2000, self.p.y - 2000))  # already looking that way: no redraw

    def test_hidden_until_dictating_then_gone_again(self):
        self.p.set_show("dictating")
        self.assertTrue(self.p.hidden())
        self.run_for(0.4)
        self.assertEqual(self.p.alpha.value(self.now[0]), 0.0)
        self.assertEqual(self.p._hit(*[v / 2 for v in (self.p.r.W, self.p.r.H)]), (None, None))
        self.p.blink_next = self.now[0]
        self.assertFalse(self.p._maybe_blink(self.now[0]))  # no redraws for an unseen pill
        self.p.show("starting")
        self.assertFalse(self.p.hidden())
        self.run_for(0.4)
        self.assertEqual(self.p.alpha.value(self.now[0]), 1.0)
        self.p.show("pasted", "Done.", 1000)
        self.p.hide()
        self.run_for(0.4)
        self.assertEqual(self.p.alpha.value(self.now[0]), 0.0)

    def test_never_shows_even_while_dictating_and_always_comes_back(self):
        self.p.set_show("never")
        self.p.show("starting")
        self.assertTrue(self.p.hidden())
        self.p.set_show("always")
        self.run_for(0.4)
        self.assertEqual(self.p.alpha.value(self.now[0]), 1.0)
        self.p.set_show("bogus")
        self.assertEqual(self.p.show_mode, "always")
