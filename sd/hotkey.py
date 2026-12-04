"""The Ctrl+Alt key, two ways to use it:

- Hold and mouth, let go: it reads and pastes (push to talk).
- Double-tap: locks on, so you can mouth without holding anything. Double-tap again to stop
  and paste. A single tap while locked does nothing, so a stray press never cuts you off.
- Esc cancels either way. A single stray tap when idle does nothing.
- Any other key pressed while holding: it was a shortcut (Ctrl+Alt+Del, Ctrl+Alt+T...),
  so watching is cancelled quietly.

Recording starts on the first press (it may turn out to be a hold), so a double-tap loses
nothing. Chaplin toggled on a bare Alt, which on Windows also opens menus and KeyTips in
the app in front; here a no-op key (VK 0xE8, the AutoHotkey mask trick) is sent while the
chord is down so letting go never opens a menu. Keys we send ourselves are ignored.
"""
import threading
import time

from pynput import keyboard

K = keyboard.Key
GROUPS = {
    "ctrl": {K.ctrl, K.ctrl_l, K.ctrl_r},
    "alt": {K.alt, K.alt_l, K.alt_r, K.alt_gr},
    "shift": {K.shift, K.shift_l, K.shift_r},
    "win": {K.cmd, K.cmd_l, K.cmd_r},
}
MASK_VK = 0xE8


def _group(key):
    for name, keys in GROUPS.items():
        if key in keys:
            return name
    return None


class ChordHotkey:
    """Callbacks: on_start(), on_lock(), on_stop(), on_cancel(reason).
    reason is "esc" (show it) or "tap" / "shortcut" (stay quiet)."""

    def __init__(self, chord, on_start, on_lock, on_stop, on_cancel, tap_ms=250, double_ms=400):
        self.chord = [c.lower() for c in chord]
        self.on_start, self.on_lock, self.on_stop, self.on_cancel = on_start, on_lock, on_stop, on_cancel
        self.tap_s = tap_ms / 1000.0
        self.double_s = double_ms / 1000.0
        self.down = set()
        # idle -> press1 -> (hold: stop) | tap1 -> (2nd press: lock) | (timeout: cancel)
        # locked -> lpress1 -> ltap1 -> (2nd press: stop) | (timeout: locked)
        self.state = "idle"
        self.t_press = 0.0
        self.t_release = 0.0
        self.gen = 0  # bumps on every change, so stale timers do nothing
        self._ctl = keyboard.Controller()
        self._lock = threading.Lock()
        self._listener = keyboard.Listener(on_press=self._press, on_release=self._release)

    def start(self):
        self._listener.start()

    def stop(self):
        self._listener.stop()

    def reset(self):
        """The app stopped on its own (time limit): go back to idle."""
        with self._lock:
            self.state = "idle"
            self.gen += 1

    # ---- helpers ----------------------------------------------------------------------
    def _chord_exact(self):
        return all(c in self.down for c in self.chord) and not (self.down - set(self.chord))

    def _mask(self):
        mk = keyboard.KeyCode.from_vk(MASK_VK)
        self._ctl.press(mk)
        self._ctl.release(mk)

    def _later(self, expect_state, fn):
        gen = self.gen

        def check():
            fire = None
            with self._lock:
                if self.gen == gen and self.state == expect_state:
                    fire = fn()
            if fire:
                fire()

        t = threading.Timer(self.double_s, check)
        t.daemon = True
        t.start()

    # ---- listener ---------------------------------------------------------------------
    def _press(self, key, injected=False):
        if injected or getattr(key, "vk", None) == MASK_VK:
            return
        fire, mask = None, False
        with self._lock:
            g = _group(key)
            was_down = g in self.down if g else False
            if g:
                self.down.add(g)
            if key == K.esc and self.state != "idle":
                self.state = "idle"
                self.gen += 1
                fire = lambda: self.on_cancel("esc")  # noqa: E731
            elif g is None and self.state == "press1":
                self.state = "idle"  # a shortcut, not dictation
                self.gen += 1
                fire = lambda: self.on_cancel("shortcut")  # noqa: E731
            elif g and not was_down and self._chord_exact():
                now = time.monotonic()
                self.gen += 1
                mask = True
                if self.state == "idle":
                    self.state, self.t_press = "press1", now
                    fire = self.on_start
                elif self.state == "tap1":
                    self.state = "lockpress"  # second tap: lock on
                    fire = self.on_lock
                elif self.state == "locked":
                    self.state, self.t_press = "lpress1", now
                elif self.state == "ltap1":
                    self.state = "finishing"  # second tap while locked: stop
                    fire = self.on_stop
        if mask:
            self._mask()
        if fire:
            fire()

    def _release(self, key, injected=False):
        if injected or getattr(key, "vk", None) == MASK_VK:
            return
        fire = None
        with self._lock:
            g = _group(key)
            if g:
                self.down.discard(g)
            held = all(c in self.down for c in self.chord)
            if held:
                return
            now = time.monotonic()
            if self.state == "press1":
                self.gen += 1
                if now - self.t_press >= self.tap_s:
                    self.state = "idle"  # it was a hold: read it
                    fire = self.on_stop
                else:
                    self.state = "tap1"  # wait for a second tap
                    self._later("tap1", self._single_tap_idle)
            elif self.state == "lockpress":
                self.state = "locked"
                self.gen += 1
            elif self.state == "lpress1":
                self.gen += 1
                if now - self.t_press < self.tap_s:
                    self.state = "ltap1"
                    self._later("ltap1", self._single_tap_locked)
                else:
                    self.state = "locked"  # a long press while locked does nothing
            elif self.state == "finishing":
                self.state = "idle"
                self.gen += 1
        if fire:
            fire()

    # ---- timers (called under the lock) -----------------------------------------------
    def _single_tap_idle(self):
        self.state = "idle"
        self.gen += 1
        return lambda: self.on_cancel("tap")

    def _single_tap_locked(self):
        self.state = "locked"
        self.gen += 1
        return None
