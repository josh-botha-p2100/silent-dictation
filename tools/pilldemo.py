"""See the capsule without dictating.

    .venv\\Scripts\\python.exe tools\\pilldemo.py --sheet     every state to .shots/pill-sheet.png + frame timing
    .venv\\Scripts\\python.exe tools\\pilldemo.py             plays the real thing on screen (idle, listening with a
                                                         fake talking mouth, thinking, pasted), loops; Ctrl+C stops
"""
import argparse
import ctypes
import math
import os
import sys
import time

ctypes.windll.shcore.SetProcessDpiAwareness(2)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import tkinter as tk  # noqa: E402

from PIL import Image  # noqa: E402

from sd.pill import SIZES, Pill, Renderer  # noqa: E402


def talking(t):
    """A mouth that opens and closes like speech: syllables with pauses between words."""
    syll = max(0.0, math.sin(t * 9.0)) * (0.6 + 0.4 * math.sin(t * 2.3))
    gap = 1.0 if (t % 1.6) < 1.25 else 0.1
    return min(1.0, syll * gap)


def history(t0, scale=1.0, n=16):
    """What the capsule would have sampled from talking() over the last n x 40 ms."""
    return [talking(t0 - i * 0.04) * scale for i in range(n)]


def sheet(scale):
    r = Renderer(scale)
    long_text = "Can you send Sam the updated board pack before the meeting on Thursday afternoon?"
    shots = [  # state, t, word, level, live, hist, voice (0 camera, 1 mic)
        ("idle", 0.0, "", 0.0, True, None, 0), ("starting", 0.2, "", 0.0, False, None, 0),
        ("listen", 0.31, "", 0.2, True, history(0.31, 0.25), 0),  # quiet mouthing
        ("listen", 0.9, "", 0.8, True, history(0.9), 0),  # wide mouthing
        ("listen", 0.55, "", 0.7, True, history(0.55, 0.9), 1),  # speaking
        ("think", 0.5, "", 0, True, None, 0), ("think", 0.9, "", 0, True, None, 0),
        ("done", 0.0, "How can we make this more accurate?", 0, True, None, 0),
        ("done", 0.0, long_text, 0, True, None, 0),
        ("warn", 0.5, "Face the camera", 0, True, None, 0), ("note", 0.0, "Too short", 0, True, None, 0),
        ("done", 0.0, "Pasted", 0, True, None, 0),
    ]
    frames, times = [], []
    for state, t, word, level, live, hist, voice in shots:
        w, h = SIZES[state]
        if state == "done":
            word = r.fit(word)
            w = r.done_width(word)
        t0 = time.perf_counter()
        img = r.render(state, w, h, 1.0, 1.0 if state != "idle" else 0.0, t, level, word, 1.0, live,
                       hist=hist, voice=voice)
        times.append((state, (time.perf_counter() - t0) * 1000))
        bg = Image.new("RGBA", img.size, (232, 234, 238, 255) if len(frames) % 2 else (40, 44, 52, 255))
        bg.alpha_composite(img)
        frames.append(bg)
    W, H = frames[0].size
    out = Image.new("RGB", (W * 3, H * ((len(frames) + 2) // 3)), "white")
    for i, f in enumerate(frames):
        out.paste(f.convert("RGB"), ((i % 3) * W, (i // 3) * H))
    path = os.path.join(ROOT, ".shots", "pill-sheet.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.save(path)
    print("saved", path)
    for state, ms in times:
        print(f"  {state:<9} {ms:5.1f} ms per frame")


class FakeCamera:
    mouth = 0.0


def live():
    root = tk.Tk()
    root.withdraw()
    cam = FakeCamera()
    pill = Pill(root, cam, root.winfo_fpixels("1i") / 96.0)
    script = [("idle", 1.6), ("starting", 0.7), ("watching", 4.4), ("reading", 1.8), ("pasted", 2.6)]
    state = {"i": 0, "t0": time.perf_counter()}
    # Mouthing for the first 2 s of watching (camera icon), then speaking (mic icon).
    pill.source_fn = lambda: ("voice" if script[state["i"]][0] == "watching"
                              and time.perf_counter() - state["t0"] > 2.0 else "lips")

    def step():
        kind, dur = script[state["i"]]
        if kind == "idle":
            pill.hide()
        else:
            pill.show(kind, "How can we make this more accurate?" if kind == "pasted" else "")
        state["t0"] = time.perf_counter()
        root.after(int(dur * 1000), advance)

    def advance():
        state["i"] = (state["i"] + 1) % len(script)
        step()

    def mouth():
        cam.mouth = talking(time.perf_counter()) if script[state["i"]][0] == "watching" else 0.0
        root.after(30, mouth)

    step()
    mouth()
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--scale", type=float, default=1.25)
    a = ap.parse_args()
    sheet(a.scale) if a.sheet else live()
