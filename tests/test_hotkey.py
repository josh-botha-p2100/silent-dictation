"""Hotkey state machine: hold, double-tap lock and stop, stray taps, Esc, shortcuts.

    .venv\\Scripts\\python.exe tests\\test_hotkey.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pynput import keyboard  # noqa: E402

from sd.hotkey import ChordHotkey  # noqa: E402

K = keyboard.Key


def make():
    log = []
    hk = ChordHotkey(
        ["ctrl", "alt"],
        on_start=lambda: log.append("start"),
        on_lock=lambda: log.append("lock"),
        on_stop=lambda: log.append("stop"),
        on_cancel=lambda r: log.append(f"cancel:{r}"),
        tap_ms=250, double_ms=400,
    )
    hk._mask = lambda: None  # never send real keys in a test
    return hk, log


def chord_down(hk):
    hk._press(K.ctrl_l)
    hk._press(K.alt_l)


def chord_up(hk):
    hk._release(K.alt_l)
    hk._release(K.ctrl_l)


def tap(hk):
    chord_down(hk)
    time.sleep(0.05)
    chord_up(hk)


def check(name, got, want):
    ok = got == want
    print(("PASS" if ok else "FAIL"), name, got if ok else f"got {got}, want {want}")
    return ok


results = []

hk, log = make()
chord_down(hk); time.sleep(0.4); chord_up(hk)
results.append(check("hold then release reads", log, ["start", "stop"]))

hk, log = make()
tap(hk); time.sleep(0.1); tap(hk)
results.append(check("double-tap locks on", log, ["start", "lock"]))
time.sleep(1.0)
results.append(check("stays locked with nothing held", log, ["start", "lock"]))
tap(hk); time.sleep(0.6)
results.append(check("single tap while locked does nothing", log, ["start", "lock"]))
tap(hk); time.sleep(0.1); tap(hk)
results.append(check("double-tap again stops", log, ["start", "lock", "stop"]))
time.sleep(0.6)
results.append(check("back to idle after stop", hk.state, "idle"))

hk, log = make()
tap(hk); time.sleep(0.6)
results.append(check("stray single tap is cancelled quietly", log, ["start", "cancel:tap"]))

hk, log = make()
tap(hk); time.sleep(0.1); tap(hk); time.sleep(0.2); hk._press(K.esc); hk._release(K.esc)
results.append(check("Esc cancels while locked", log, ["start", "lock", "cancel:esc"]))

hk, log = make()
chord_down(hk); hk._press(keyboard.KeyCode.from_char("t")); hk._release(keyboard.KeyCode.from_char("t")); chord_up(hk)
results.append(check("Ctrl+Alt+T is a shortcut, cancelled", log, ["start", "cancel:shortcut"]))

hk, log = make()
chord_down(hk)
for _ in range(5):
    hk._press(K.alt_l)  # key auto-repeat while holding
time.sleep(0.4); chord_up(hk)
results.append(check("auto-repeat while holding is ignored", log, ["start", "stop"]))

print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
