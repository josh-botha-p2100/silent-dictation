"""The notepad that opens from the capsule's bubble: a pad to dictate or type into, and your
recent dictations under it. Click a recent line to copy it, or Add to put it in the pad.

While the notepad has the keyboard, a finished dictation goes straight into the pad at the
cursor instead of being pasted with Ctrl+V; the line under the title says whether it will.
The pad is kept in notepad.txt (local, gitignored) so it is still there next time.

Look: a white sheet with Windows 11 rounded corners and a hairline border; the pad is a soft
grey well with rounded corners (drawn with PIL so the edges are smooth); one type family,
headings at semibold; tabular word count; rows tint on hover. Opaque, not glass: it holds text.
"""
import ctypes
import os
import time
import tkinter as tk
import tkinter.font as tkfont

from PIL import Image, ImageDraw, ImageTk

from .config import ROOT

PAD_FILE = os.path.join(ROOT, "notepad.txt")
SIZE = (360, 500)  # logical px
PAD_H = 176  # the pad's well

SURFACE = "#ffffff"
WELL = "#f4f5f7"
INK = "#15171a"
MUTED = "#6b7178"
FAINT = "#9aa0a6"
LINE = "#e8eaed"
HOVER = "#f4f5f7"
GOOD = "#16a34a"
FONT = "Segoe UI Variable Text"
SEMIBOLD = "Segoe UI Semibold"  # headings top out at 600; tk "bold" is 700

user32 = ctypes.windll.user32
dwm = ctypes.windll.dwmapi


def ago(ts, now=None):
    s = max(0, (now or time.time()) - ts)
    if s < 60:
        return "now"
    if s < 3600:
        return f"{int(s // 60)} min ago"
    if s < 86400:
        return f"{int(s // 3600)} h ago"
    return time.strftime("%d %b", time.localtime(ts)).lstrip("0")


def rounded(w, h, r, fill, bg, ss=4):
    """A smooth rounded rectangle as a Tk image (Tk's own canvas shapes have jagged edges)."""
    img = Image.new("RGB", (w * ss, h * ss), bg)
    ImageDraw.Draw(img).rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], radius=r * ss, fill=fill)
    return ImageTk.PhotoImage(img.resize((w, h), Image.LANCZOS))


class Link(tk.Label):
    """A small text button: muted until the pointer is on it, then ink on a soft fill."""

    def __init__(self, parent, text, command, size=9, font=FONT, fg=MUTED, bg=SURFACE):
        super().__init__(parent, text=text, bg=bg, fg=fg, cursor="hand2", padx=6, pady=1,
                         font=(font, size))
        self._bg, self._fg, self.command = bg, fg, command
        self.bind("<Enter>", lambda e: self.config(bg=HOVER, fg=INK))
        self.bind("<Leave>", lambda e: self.config(bg=self._bg, fg=self._fg))
        self.bind("<ButtonRelease-1>", lambda e: self.command())

    def set_bg(self, bg):
        self._bg = bg
        self.config(bg=bg)

    def flash(self, text, ms=1200):
        old = self.cget("text")
        self.config(text=text)
        self.after(ms, lambda: self.winfo_exists() and self.config(text=old))


class Notepad:
    def __init__(self, root, scale, recent_fn=None, on_close=None):
        self.root, self.S = root, scale
        self.recent_fn = recent_fn  # () -> [(text, unix time)], newest first
        self.on_close = on_close
        self.visible = False
        self._save_job = self._status_job = None
        S = scale
        self.w, self.h = int(SIZE[0] * S), int(SIZE[1] * S)
        pad = self.pad = int(18 * S)
        win = self.win = tk.Toplevel(root)
        win.withdraw()
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.configure(bg=SURFACE)

        # Header: title and close; drag it to move the window. Under it, where dictation goes.
        head = tk.Frame(win, bg=SURFACE)
        head.pack(fill="x", padx=(pad, int(10 * S)), pady=(int(14 * S), 0))
        title = tk.Label(head, text="Notepad", bg=SURFACE, fg=INK, font=(SEMIBOLD, 12))
        title.pack(side="left")
        Link(head, "✕", self.hide, size=10).pack(side="right")
        for w in (head, title):
            w.bind("<ButtonPress-1>", self._grab)
            w.bind("<B1-Motion>", self._drag)
        st = tk.Frame(win, bg=SURFACE)
        st.pack(fill="x", padx=pad, pady=(int(2 * S), int(12 * S)))
        self.dot = tk.Label(st, text="●", bg=SURFACE, fg=FAINT, font=(FONT, 7))
        self.dot.pack(side="left")
        self.status = tk.Label(st, text="", bg=SURFACE, fg=MUTED, font=(FONT, 9))
        self.status.pack(side="left", padx=(int(4 * S), 0))

        # The pad: a rounded grey well with the text inside it.
        ww, wh = self.w - 2 * pad, int(PAD_H * S)
        self._well = rounded(ww, wh, int(12 * S), WELL, SURFACE)
        well = tk.Label(win, image=self._well, bg=SURFACE, bd=0)
        well.pack(padx=pad)
        inset = int(12 * S)
        self.text = tk.Text(well, wrap="word", relief="flat", bd=0, bg=WELL, fg=INK,
                            insertbackground=INK, insertwidth=max(1, int(1.5 * S)),
                            selectbackground="#d3e3fd", selectforeground=INK, font=(FONT, 10),
                            padx=0, pady=0, undo=True, highlightthickness=0, spacing1=1, spacing2=3)
        self.text.place(x=inset, y=inset - int(2 * S), width=ww - 2 * inset, height=wh - 2 * inset)
        self.text.bind("<<Modified>>", self._modified)
        self.text.bind("<FocusIn>", lambda e: self._status())
        self.text.bind("<FocusOut>", lambda e: self._status())

        # Under the pad: word count, then Clear and Copy.
        foot = tk.Frame(win, bg=SURFACE)
        foot.pack(fill="x", padx=(pad, pad - int(6 * S)), pady=(int(6 * S), 0))
        self.words = tk.Label(foot, text="", bg=SURFACE, fg=FAINT, font=(FONT, 8))
        self.words.pack(side="left")
        self.copy_all = Link(foot, "Copy", self._copy_all, font=SEMIBOLD, fg=INK)
        self.copy_all.pack(side="right")
        Link(foot, "Clear", self._clear).pack(side="right")

        # Recent dictations.
        rh = tk.Frame(win, bg=SURFACE)
        rh.pack(fill="x", padx=pad, pady=(int(18 * S), int(4 * S)))
        tk.Label(rh, text="Recent", bg=SURFACE, fg=INK, font=(SEMIBOLD, 10)).pack(side="left")
        self.count = tk.Label(rh, text="", bg=SURFACE, fg=FAINT, font=(FONT, 9))
        self.count.pack(side="left", padx=(int(6 * S), 0))
        tk.Label(rh, text="Click to copy", bg=SURFACE, fg=FAINT, font=(FONT, 8)).pack(side="right")
        self.canvas = tk.Canvas(win, bg=SURFACE, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True, padx=int(8 * S), pady=(0, int(10 * S)))
        self.rows = tk.Frame(self.canvas, bg=SURFACE)
        self._rows_id = self.canvas.create_window(0, 0, window=self.rows, anchor="nw")
        self.rows.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._rows_id, width=e.width))
        win.bind("<MouseWheel>", self._wheel)
        self.row_font = tkfont.Font(family=FONT, size=9)
        self._load()
        self._count_words()

    # -- the window ------------------------------------------------------------------------------
    def hwnd(self):
        wid = self.win.winfo_id()
        return user32.GetParent(wid) or wid

    def show(self, right, bottom, area=None):
        """Open with its bottom-right corner near (right, bottom) on screen, inside area
        (left, top, right, bottom) if given, and take the keyboard so dictation lands here."""
        x, y = int(right - self.w), int(bottom - self.h)
        if area:
            x = max(area[0] + 8, min(x, area[2] - self.w - 8))
            y = max(area[1] + 8, min(y, area[3] - self.h - 8))
        self.win.geometry(f"{self.w}x{self.h}+{x}+{y}")
        self.refresh()
        self.win.deiconify()
        self.win.lift()
        self._frame()
        self.visible = True
        self._status()
        self.win.after(30, self.focus)

    def focus(self):
        self.win.focus_force()
        self.text.focus_set()

    def hide(self):
        if not self.visible:
            return
        self._save()
        self.win.withdraw()
        self.visible = False
        if self._status_job:
            self.win.after_cancel(self._status_job)
            self._status_job = None
        if self.on_close:
            self.on_close()

    def has_keyboard(self):
        return self.visible and user32.GetForegroundWindow() == self.hwnd()

    def _frame(self):
        """Windows 11 rounded corners and a hairline border in place of the square frame."""
        h = self.hwnd()
        for attr, val in ((33, 2), (34, 0x00EDEAE8)):  # DWMWA_WINDOW_CORNER_PREFERENCE, BORDER_COLOR
            try:
                v = ctypes.c_int(val)
                dwm.DwmSetWindowAttribute(h, attr, ctypes.byref(v), ctypes.sizeof(v))
            except Exception:
                pass

    def _status(self):
        """Says where the next dictation goes; checks again twice a second while open."""
        if self._status_job:
            self.win.after_cancel(self._status_job)
            self._status_job = None
        if not self.visible:
            return
        if self.has_keyboard():
            self.dot.config(fg=GOOD)
            self.status.config(text="Dictation goes into this pad")
        else:
            self.dot.config(fg=FAINT)
            self.status.config(text="Click the pad to dictate into it")
        self._status_job = self.win.after(500, self._status)

    def _grab(self, e):
        self._dx, self._dy = e.x_root - self.win.winfo_x(), e.y_root - self.win.winfo_y()

    def _drag(self, e):
        self.win.geometry(f"+{e.x_root - self._dx}+{e.y_root - self._dy}")

    def _wheel(self, e):
        if str(e.widget).startswith(str(self.text)):
            return
        self.canvas.yview_scroll(int(-e.delta / 120), "units")

    # -- the pad ---------------------------------------------------------------------------------
    def insert(self, text):
        """Put a dictation in at the cursor, with a space before it when it follows a word."""
        if not text:
            return
        before = self.text.get("insert -1c", "insert")
        if before and not before.isspace():
            text = " " + text
        self.text.insert("insert", text)
        self.text.see("insert")
        self.text.edit_separator()

    def _copy_all(self):
        body = self.text.get("1.0", "end-1c").strip()
        if body:
            self._clip(body)
            self.copy_all.flash("Copied")

    def _clear(self):
        self.text.delete("1.0", "end")

    def _clip(self, text):
        self.root.clipboard_clear()
        self.root.clipboard_append(text)

    def _count_words(self):
        n = len(self.text.get("1.0", "end-1c").split())
        self.words.config(text=f"{n} word{'s' if n != 1 else ''}" if n else "Empty")

    def _modified(self, _e=None):
        if not self.text.edit_modified():
            return
        self.text.edit_modified(False)
        self._count_words()
        if self._save_job:
            self.win.after_cancel(self._save_job)
        self._save_job = self.win.after(600, self._save)

    def _load(self):
        try:
            with open(PAD_FILE, "r", encoding="utf-8") as f:
                self.text.insert("1.0", f.read())
        except OSError:
            pass
        self.text.edit_reset()
        self.text.edit_modified(False)

    def _save(self):
        self._save_job = None
        try:
            with open(PAD_FILE, "w", encoding="utf-8") as f:
                f.write(self.text.get("1.0", "end-1c"))
        except OSError:
            pass

    # -- recent dictations -----------------------------------------------------------------------
    def refresh(self):
        items = list(self.recent_fn() if self.recent_fn else [])
        for w in self.rows.winfo_children():
            w.destroy()
        self.count.config(text=str(len(items)) if items else "")
        if not items:
            tk.Label(self.rows, text="Your dictations will show here.", bg=SURFACE, fg=MUTED,
                     font=(FONT, 9), anchor="w").pack(fill="x", padx=int(10 * self.S), pady=int(8 * self.S))
        now = time.time()
        for text, ts in items:
            self._row(text, ts, now)
        self.canvas.yview_moveto(0)

    def _row(self, text, ts, now):
        """One dictation: two lines of it, then when and Add. The whole row copies."""
        S = self.S
        row = tk.Frame(self.rows, bg=SURFACE, cursor="hand2")
        row.pack(fill="x")
        body = tk.Label(row, text=self._two_lines(text), bg=SURFACE, fg=INK, font=(FONT, 9), anchor="w",
                        justify="left", wraplength=int((SIZE[0] - 2 * 18 - 4) * S), cursor="hand2")
        body.pack(fill="x", padx=int(10 * S), pady=(int(8 * S), 0))
        meta = tk.Frame(row, bg=SURFACE)
        meta.pack(fill="x", padx=int(10 * S), pady=(int(2 * S), int(8 * S)))
        when = tk.Label(meta, text=ago(ts, now), bg=SURFACE, fg=FAINT, font=(FONT, 8), cursor="hand2")
        when.pack(side="left")
        add = Link(meta, "Add to pad", lambda t=text: (self.insert(t), self.focus()), size=8)
        add.pack(side="right")
        plain = (row, body, meta, when)

        def tint(colour):
            for w in plain:
                w.config(bg=colour)
            add.set_bg(colour)

        def copy(_e=None):
            self._clip(text)
            when.config(text="Copied", fg=GOOD)
            when.after(1200, lambda: when.winfo_exists() and when.config(text=ago(ts), fg=FAINT))

        for w in plain:
            w.bind("<Enter>", lambda e: tint(HOVER))
            w.bind("<Leave>", lambda e: tint(SURFACE))
            w.bind("<ButtonRelease-1>", copy)
        add.bind("<Enter>", lambda e: (tint(HOVER), add.config(fg=INK)), add=False)

    def _two_lines(self, text):
        """Cut a long dictation at a word so it fits about two lines."""
        limit = int((SIZE[0] - 2 * 18 - 4) * self.S) * 2 - self.row_font.measure("...") - 20
        if self.row_font.measure(text) <= limit:
            return text
        words, out = text.split(), ""
        for w in words:
            nxt = (out + " " + w).strip()
            if self.row_font.measure(nxt) > limit:
                break
            out = nxt
        return out + "..."
