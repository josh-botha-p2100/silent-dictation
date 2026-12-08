"""Live camera view while dictating: your face with the green tracking lines, the mouth patch
the lip model reads, and whether you are facing the camera. Floats above the status band and
never takes focus. Drag it anywhere (it remembers, "camera_view_offset" in config.json);
double-click it to put it back above the capsule. Turn it off with "show_camera": false."""
import tkinter as tk

import numpy as np
from PIL import Image, ImageTk

from . import tracking
from .overlay import BG, FG, GWL_EXSTYLE, WS_EX_TRANSPARENT, passive, user32, work_area

MUTED = "#a1a7b0"
GOOD, WARN = "#4ade80", "#f5b14c"


class Preview:
    def __init__(self, root, overlay, camera, turn_warn=0.25, offset=(0, 0), on_moved=None):
        self.overlay = overlay
        self.offset = (int(offset[0]), int(offset[1])) if offset else (0, 0)
        self.on_moved = on_moved  # called with the new (dx, dy) after a drag
        self._drag = None
        self.camera = camera
        self.turn_warn = turn_warn
        self.mesh = camera.mesh
        s = overlay.scale
        self.s = s
        self.vw, self.vh = int(288 * s), int(162 * s)  # camera view, 16:9
        self.pw = int(104 * s)  # mouth patch
        pad = int(10 * s)
        self.w = pad + self.vw + pad + self.pw + pad
        self.h = pad + self.vh + int(28 * s) + pad
        self.win = tk.Toplevel(root)
        self.win.overrideredirect(True)
        self.win.configure(bg=BG)
        self.win.attributes("-topmost", True)
        self.win.attributes("-alpha", 0.0)
        self.view = tk.Label(self.win, bg="#000000", bd=0)
        self.view.place(x=pad, y=pad, width=self.vw, height=self.vh)
        self.patch = tk.Label(self.win, bg="#000000", bd=0)
        self.patch.place(x=pad * 2 + self.vw, y=pad, width=self.pw, height=self.pw)
        tk.Label(self.win, text="What it reads", bg=BG, fg=MUTED, font=("Segoe UI Variable Text", 8)).place(
            x=pad * 2 + self.vw, y=pad + self.pw + int(4 * s))
        self.status = tk.Label(self.win, text="", bg=BG, fg=FG, font=("Segoe UI Variable Text", 9), anchor="w")
        self.status.place(x=pad, y=pad + self.vh + int(6 * s), width=self.vw)
        work = work_area()
        x = work.left + (work.right - work.left - self.w) // 2
        if hasattr(overlay, "top"):
            y = overlay.top() - int(12 * s) - self.h  # sits just above the capsule
        else:
            y = work.bottom - overlay.h - int(28 * s) - int(10 * s) - self.h
        self.win.geometry(f"{self.w}x{self.h}+{x}+{y}")
        self.win.update_idletasks()
        passive(self.win)
        self._take_clicks()
        for w in (self.win, self.view, self.patch, self.status):
            w.bind("<ButtonPress-1>", self._press)
            w.bind("<B1-Motion>", self._move)
            w.bind("<ButtonRelease-1>", self._release)
            w.bind("<Double-Button-1>", self._reset)
            w.configure(cursor="fleur")
        self.active = False
        self._job = None

    def place(self):
        """Just above the capsule, on whichever screen it is on now."""
        if not hasattr(self.overlay, "anchor"):
            return
        x, y = self._home()
        self.win.geometry(f"{self.w}x{self.h}+{x + self.offset[0]}+{y + self.offset[1]}")

    def _home(self):
        """Centred just above the capsule."""
        cx, top = self.overlay.anchor()
        return cx - self.w // 2, top - int(12 * self.s) - self.h

    def _take_clicks(self):
        """passive() makes it click-through; the view takes clicks (for dragging) but still never
        takes focus, so typing stays in your app."""
        hwnd = user32.GetParent(self.win.winfo_id()) or self.win.winfo_id()
        ex = user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
        user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, ex & ~WS_EX_TRANSPARENT)

    def _press(self, e):
        self._drag = (e.x_root, e.y_root, self.win.winfo_x(), self.win.winfo_y())

    def _move(self, e):
        if self._drag:
            x0, y0, wx, wy = self._drag
            self.win.geometry(f"+{wx + e.x_root - x0}+{wy + e.y_root - y0}")

    def _release(self, e):
        if not self._drag or not hasattr(self.overlay, "anchor"):
            self._drag = None
            return
        self._drag = None
        hx, hy = self._home()
        self.offset = (self.win.winfo_x() - hx, self.win.winfo_y() - hy)
        if self.on_moved:
            self.on_moved(self.offset)

    def _reset(self, e=None):
        self._drag = None
        self.offset = (0, 0)
        if hasattr(self.overlay, "anchor"):
            self.place()
        if self.on_moved:
            self.on_moved(self.offset)

    def start(self):
        self.place()
        self.active = True
        self.status.config(text="Starting camera", fg=MUTED)
        self.view.config(image="")
        self.patch.config(image="")
        self.win.attributes("-topmost", True)
        self.win.attributes("-alpha", 0.96)
        self._tick()

    def stop(self):
        self.active = False
        if self._job:
            self.win.after_cancel(self._job)
            self._job = None
        self.win.attributes("-alpha", 0.0)

    def _tick(self):
        if not self.active:
            return
        v = self.camera.view
        if v is not None:
            img = tracking.draw(v["rgb"], v["mesh"], v["kp"], self.mesh, (self.vw, self.vh))
            self._img = ImageTk.PhotoImage(img)
            self.view.config(image=self._img)
            if v["kp_full"] is not None:
                patch = tracking.mouth_patch(v["grey"], v["kp_full"])
                if patch is not None:
                    p = Image.fromarray(np.ascontiguousarray(patch)).resize((self.pw, self.pw), Image.BILINEAR)
                    self._patch = ImageTk.PhotoImage(p)
                    self.patch.config(image=self._patch)
            words, t = tracking.turn_words(v["kp"], self.turn_warn)
            ok = t is not None and abs(t) <= self.turn_warn
            self.status.config(text=words, fg=GOOD if ok else WARN)
        self._job = self.win.after(66, self._tick)  # about 15 frames a second
