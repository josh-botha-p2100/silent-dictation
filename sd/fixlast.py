"""Fix last: correct the last lip-read dictation and keep it as training data.

Press Ctrl+Alt+F after a lip-read take. A small box shows what was typed; change it to what
you actually said and press Enter. The take's mouth crops (96x96 greyscale, the same thing
train_record.py saves) and your text go to training/clips and training/fixes.jsonl, both
gitignored and never uploaded. train_finetune.py learns from them next time and reports
how the model does on your real dictation apart from the scripted sentences.

Your first fine-tune learned only from scripted sentences and felt worse in real use; real
takes, with what you really said, are the data that fixes that. A take the reader got right
is worth saving too: open the box and press Enter without changing anything.

Only takes that went through the lip reader have mouth crops. A voice-only take has nothing
for the lip model to learn from, so the capsule says so instead of opening the box.
"""
import ctypes
import datetime as dt
import json
import os
import threading
import tkinter as tk
import traceback
from ctypes import wintypes

import numpy as np

from .config import ROOT

TRAIN = os.path.join(ROOT, "training")
CLIPS = os.path.join(TRAIN, "clips")
FIXES = os.path.join(TRAIN, "fixes.jsonl")
ICON = os.path.join(ROOT, "assets", "icon.ico")

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

MODS = {"alt": 0x0001, "ctrl": 0x0002, "shift": 0x0004, "win": 0x0008}
NAMED = {"backspace": 0x08, "tab": 0x09, "enter": 0x0D, "space": 0x20,
         **{f"f{i}": 0x6F + i for i in range(1, 13)}}
MOD_NOREPEAT = 0x4000
WM_HOTKEY, WM_QUIT = 0x0312, 0x0012

# Light, like the recording window (train_record.py).
CARD, INK, MUTED, LINE, FIELD = "#ffffff", "#15171a", "#6b7280", "#d7dbe0", "#f6f7f9"
FONT = "Segoe UI Variable Text"


# ---- saving ---------------------------------------------------------------------------
def tidy(text):
    """One line, single spaces."""
    return " ".join((text or "").split())


def count_fixes(path=FIXES):
    try:
        with open(path, encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
    except OSError:
        return 0


def save_fix(take, said, clips=CLIPS, fixes=FIXES):
    """Saves the take's mouth crops and what you said. Returns the label record.
    Raises ValueError when there is no text or no lip video."""
    said = tidy(said)
    if not said:
        raise ValueError("no text")
    crops = take.get("crops")
    if crops is None or len(crops) == 0:
        raise ValueError("no lip video in that take")
    crops = np.asarray(crops, dtype=np.uint8)
    if crops.ndim != 3 or crops.shape[1:] != (96, 96):
        raise ValueError(f"unexpected crop shape {crops.shape}")
    os.makedirs(clips, exist_ok=True)
    now = dt.datetime.now()
    cid = "fix-" + now.strftime("%Y%m%d-%H%M%S-%f")
    np.savez_compressed(os.path.join(clips, cid + ".npz"), crops=crops)
    pasted = take.get("text") or ""
    rec = {"id": cid, "text": said, "source": "dictation", "pasted": pasted, "changed": tidy(pasted) != said,
           "guesses": list(take.get("guesses") or [])[:5], "mode": take.get("mode"),
           "head_turn": take.get("head_turn"), "face_ratio": take.get("face_ratio"),
           "seconds": take.get("seconds"), "frames": int(len(crops)), "taken": take.get("at"),
           "at": now.isoformat(timespec="seconds")}
    with open(fixes, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


# ---- the shortcut ---------------------------------------------------------------------
def parse_keys(keys):
    """["ctrl", "alt", "f"] -> (modifier flags, virtual key code)."""
    mods, vk = 0, None
    for k in keys:
        k = str(k).lower()
        if k in MODS:
            mods |= MODS[k]
        elif k in NAMED:
            vk = NAMED[k]
        elif len(k) == 1 and k.isalnum():
            vk = ord(k.upper())
        else:
            raise ValueError(f"unknown key {k!r}")
    if vk is None or not mods:
        raise ValueError("a shortcut needs at least one of ctrl/alt/shift/win and one other key")
    return mods, vk


class GlobalHotkey:
    """One system-wide shortcut through RegisterHotKey, so the app in front never receives it
    (Ctrl+Alt+F is insert footnote in Word). Calls callback() on its own thread."""

    def __init__(self, keys, callback):
        self.mods, self.vk = parse_keys(keys)
        self.callback = callback
        self.ok = None
        self._tid = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="fix-hotkey")

    def start(self, timeout=2.0):
        """True if the shortcut is ours, False if another app already has it."""
        self._thread.start()
        self._ready.wait(timeout)
        return bool(self.ok)

    def _run(self):
        self._tid = kernel32.GetCurrentThreadId()
        self.ok = bool(user32.RegisterHotKey(None, 1, self.mods | MOD_NOREPEAT, self.vk))
        self._ready.set()
        if not self.ok:
            return
        msg = wintypes.MSG()
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY:
                    try:
                        self.callback()
                    except Exception:
                        traceback.print_exc()
        finally:
            user32.UnregisterHotKey(None, 1)

    def stop(self):
        if self._tid and self.ok:
            user32.PostThreadMessageW(self._tid, WM_QUIT, 0, 0)


def bring_to_front(hwnd):
    """Focus our window. Only called right after you pressed the shortcut, never while
    recording. Borrowing the foreground thread's input is the usual way past Windows'
    focus-stealing guard."""
    fg = user32.GetForegroundWindow()
    me = kernel32.GetCurrentThreadId()
    other = user32.GetWindowThreadProcessId(fg, None) if fg else 0
    attached = bool(other and other != me and user32.AttachThreadInput(other, me, True))
    try:
        user32.SetForegroundWindow(hwnd)
        user32.BringWindowToTop(hwnd)
    finally:
        if attached:
            user32.AttachThreadInput(other, me, False)


# ---- the box --------------------------------------------------------------------------
class FixBox:
    """Shows what was typed and a field for what you said. Enter saves, Esc closes.
    on_save(text) is called on the Tk thread."""

    def __init__(self, root, take, on_save, scale=1.0, place=None, focus=True):
        self.on_save = on_save
        self.prev = user32.GetForegroundWindow()  # handed back when the box closes
        s = scale
        pad, wrap = int(20 * s), int(480 * s)
        w = self.win = tk.Toplevel(root, bg=CARD)
        w.withdraw()
        w.title("Fix last dictation")
        try:
            w.iconbitmap(ICON)
        except tk.TclError:
            pass
        w.resizable(False, False)
        w.attributes("-topmost", True)
        pasted = take.get("text") or ""
        tk.Label(w, text="It typed", bg=CARD, fg=MUTED, font=(FONT, 9)).pack(anchor="w", padx=pad, pady=(pad, 0))
        tk.Label(w, text=pasted or "Nothing: it could not read this take.", bg=CARD, fg=MUTED,
                 font=(FONT, 11), wraplength=wrap, justify="left").pack(anchor="w", padx=pad)
        tk.Label(w, text="What you said", bg=CARD, fg=INK, font=(FONT, 9, "bold")).pack(
            anchor="w", padx=pad, pady=(int(14 * s), int(4 * s)))
        lines = max(2, min(5, len(pasted) // 55 + 1))
        t = self.text = tk.Text(w, height=lines, width=52, wrap="word", font=(FONT, 12), bg=FIELD, fg=INK,
                                insertbackground=INK, relief="flat", bd=0, padx=int(10 * s), pady=int(8 * s),
                                highlightthickness=1, highlightbackground=LINE, highlightcolor=INK)
        t.pack(fill="x", padx=pad)
        t.insert("1.0", pasted)
        t.tag_add("sel", "1.0", "end-1c")  # typing replaces it all; arrow keys keep it to edit
        t.mark_set("insert", "end-1c")
        foot = tk.Frame(w, bg=CARD)
        foot.pack(fill="x", padx=pad, pady=(int(12 * s), pad))
        tk.Label(foot, text="Enter saves it to teach from. Esc closes. Write numbers as words.",
                 bg=CARD, fg=MUTED, font=(FONT, 9)).pack(side="left")
        tk.Button(foot, text="Save", command=self.save, bg=INK, fg=CARD, activebackground="#2b2f35",
                  activeforeground=CARD, relief="flat", bd=0, font=(FONT, 10, "bold"),
                  padx=int(16 * s), pady=int(4 * s), cursor="hand2").pack(side="right")
        tk.Button(foot, text="Cancel", command=self.close, bg=CARD, fg=INK, activebackground=FIELD,
                  relief="flat", bd=0, font=(FONT, 10), padx=int(12 * s), pady=int(4 * s),
                  cursor="hand2").pack(side="right", padx=(0, int(6 * s)))
        t.bind("<Return>", lambda e: (self.save(), "break")[1])
        t.bind("<KP_Enter>", lambda e: (self.save(), "break")[1])
        w.bind("<Escape>", lambda e: self.close())
        w.protocol("WM_DELETE_WINDOW", self.close)
        w.update_idletasks()
        if place is None:
            work = wintypes.RECT()
            user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(work), 0)
            x = work.left + (work.right - work.left - w.winfo_reqwidth()) // 2
            y = work.bottom - w.winfo_reqheight() - int(120 * s)  # just above the capsule
        else:
            x, y = place
        w.geometry(f"+{x}+{y}")
        w.deiconify()
        if focus:
            w.lift()
            bring_to_front(int(w.wm_frame(), 16))
            w.focus_force()
            t.focus_set()

    def alive(self):
        try:
            return bool(self.win.winfo_exists())
        except tk.TclError:
            return False

    def focus(self):
        if self.alive():
            bring_to_front(int(self.win.wm_frame(), 16))
            self.text.focus_set()

    def save(self):
        said = tidy(self.text.get("1.0", "end-1c"))
        if not said:
            self.text.configure(highlightbackground="#c2410c")
            return
        self.close()
        self.on_save(said)

    def close(self):
        if not self.alive():
            return
        self.win.destroy()
        if self.prev:
            user32.SetForegroundWindow(self.prev)  # back to where you were typing
