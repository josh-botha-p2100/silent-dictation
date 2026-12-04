"""A small dark band above the taskbar: one state word, no
transcript, no hints. It never takes focus or clicks, so the app you are typing into keeps
the cursor. Runs on the Tk main thread; call `show` only from there (use `root.after`).
"""
import ctypes
import tkinter as tk
from ctypes import wintypes

user32 = ctypes.windll.user32

GWL_EXSTYLE = -20
WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000
DWMWA_WINDOW_CORNER_PREFERENCE = 33
DWMWCP_ROUND = 2

BG = "#1b1d21"
FG = "#f2f3f5"
DOTS = {
    "starting": "#9aa0a6",
    "watching": "#ff5a4f",
    "noface": "#f5b14c",
    "reading": "#6ea8ff",
    "pasted": "#4cc38a",
    "quiet": "#9aa0a6",
}
ALPHA = 0.94


def passive(win):
    """Make a Tk window float on top without ever taking focus or clicks, with rounded corners."""
    hwnd = user32.GetParent(win.winfo_id()) or win.winfo_id()
    user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    ex = user32.GetWindowLongPtrW(wintypes.HWND(hwnd), GWL_EXSTYLE)
    ex |= WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_TOPMOST
    user32.SetWindowLongPtrW(wintypes.HWND(hwnd), GWL_EXSTYLE, ex)
    try:
        pref = ctypes.c_int(DWMWCP_ROUND)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            wintypes.HWND(hwnd), DWMWA_WINDOW_CORNER_PREFERENCE, ctypes.byref(pref), ctypes.sizeof(pref)
        )
    except Exception:
        pass


def work_area():
    work = wintypes.RECT()
    user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(work), 0)  # SPI_GETWORKAREA
    return work


class Overlay:
    def __init__(self, root):
        self.root = root
        self.scale = root.winfo_fpixels("1i") / 96.0
        self.w, self.h = int(140 * self.scale), int(36 * self.scale)
        root.overrideredirect(True)
        root.configure(bg=BG)
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.0)
        self.canvas = tk.Canvas(root, width=self.w, height=self.h, bg=BG, highlightthickness=0, bd=0)
        self.canvas.pack()
        r = int(4 * self.scale)
        cx, cy = int(18 * self.scale), self.h // 2
        self.dot = self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill=DOTS["starting"], outline="")
        self.text = self.canvas.create_text(
            int(30 * self.scale), cy, anchor="w", fill=FG, text="", font=("Segoe UI Variable Text", 10)
        )
        self._place()
        root.update_idletasks()
        self._style()
        self._hide_job = None
        self._fade_job = None

    def _place(self):
        work = wintypes.RECT()
        user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(work), 0)  # SPI_GETWORKAREA
        x = work.left + (work.right - work.left - self.w) // 2
        y = work.bottom - self.h - int(28 * self.scale)
        self.root.geometry(f"{self.w}x{self.h}+{x}+{y}")

    def _style(self):
        passive(self.root)

    def show(self, kind, word, hide_after_ms=None):
        for job in (self._hide_job, self._fade_job):
            if job:
                self.root.after_cancel(job)
        self._hide_job = self._fade_job = None
        self.canvas.itemconfigure(self.dot, fill=DOTS.get(kind, DOTS["quiet"]))
        self.canvas.itemconfigure(self.text, text=word)
        self._center()
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", ALPHA)
        if hide_after_ms:
            self._hide_job = self.root.after(hide_after_ms, self.hide)

    def _center(self):
        """Centre the dot and word as one group in the band."""
        x0, _, x1, _ = self.canvas.bbox(self.text)
        r = int(4 * self.scale)
        gap = int(8 * self.scale)
        start = (self.w - (2 * r + gap + (x1 - x0))) // 2
        cy = self.h // 2
        self.canvas.coords(self.dot, start, cy - r, start + 2 * r, cy + r)
        self.canvas.coords(self.text, start + 2 * r + gap, cy)

    def hide(self, step=0):
        steps = 6
        if step >= steps:
            self.root.attributes("-alpha", 0.0)
            self._fade_job = None
            return
        self.root.attributes("-alpha", ALPHA * (1 - (step + 1) / steps))
        self._fade_job = self.root.after(25, self.hide, step + 1)
