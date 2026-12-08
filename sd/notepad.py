"""The box that opens beside the capsule, with two tabs.

Ask: a question about your work, typed or dictated (a dictation into the empty question asks
it at once); the answer comes from your own notes (sd/ask.py) with the notes it used under it,
click one to open it.

Notepad: a pad to dictate or type into, and your recent dictations under it. Click a recent
line to copy it, or Add to put it in the pad.

While the notepad has the keyboard, a finished dictation goes straight into the pad at the
cursor instead of being pasted with Ctrl+V; the line under the title says whether it will.
The pad is kept in notepad.txt (local, gitignored) so it is still there next time.

Look: a sheet with Windows 11 rounded corners and a hairline border, white in light mode and
near-black in dark mode (it follows the capsule, which follows Windows); the pad is a soft
well with rounded corners (drawn with PIL so the edges are smooth); one type family,
headings at semibold; tabular word count; rows tint on hover. Opaque, not glass: it holds text.
"""
import ctypes
import os
import threading
import time
import tkinter as tk
import tkinter.font as tkfont

from PIL import Image, ImageDraw, ImageTk

from .config import ROOT

PAD_FILE = os.path.join(ROOT, "notepad.txt")
SIZE = (360, 500)  # logical px
PAD_H = 176  # the pad's well

PALETTES = {
    True: dict(SURFACE="#ffffff", WELL="#f4f5f7", INK="#15171a", MUTED="#6b7178", FAINT="#9aa0a6",
               LINE="#e8eaed", HOVER="#f4f5f7", GOOD="#16a34a", SELECT="#d3e3fd", BORDER=0x00EDEAE8),
    False: dict(SURFACE="#1c1d20", WELL="#26272b", INK="#ececee", MUTED="#a2a7ad", FAINT="#787e85",
                LINE="#303236", HOVER="#26272b", GOOD="#4ade80", SELECT="#2f4a6e", BORDER=0x00363330),
}
SURFACE = WELL = INK = MUTED = FAINT = LINE = HOVER = GOOD = SELECT = BORDER = None


def use_theme(light):
    """Set the colours for light (True) or dark (False) before building a window."""
    globals().update(PALETTES[bool(light)])


use_theme(True)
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

    def __init__(self, parent, text, command, size=9, font=FONT, fg=None, bg=None):
        fg, bg = fg or MUTED, bg or SURFACE  # read now: the theme can change between windows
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
    def __init__(self, root, scale, recent_fn=None, on_close=None, light=True, ask_fn=None, view="ask"):
        use_theme(light)
        self.light = bool(light)
        self.ask_fn = ask_fn  # (question, callback(result)) or None: asking is not set up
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

        # Header: the two tabs and close; drag it to move the window. Under it, what to do here.
        head = tk.Frame(win, bg=SURFACE)
        head.pack(fill="x", padx=(pad, int(10 * S)), pady=(int(14 * S), 0))
        self.tabs = {}
        for name, label in (("ask", "Ask"), ("note", "Notepad")):
            t = tk.Label(head, text=label, bg=SURFACE, fg=MUTED, font=(SEMIBOLD, 12), cursor="hand2",
                         padx=0)
            t.pack(side="left", padx=(0, int(14 * S)))
            t.bind("<ButtonRelease-1>", lambda e, n=name: (self.show_view(n), self.focus()))
            self.tabs[name] = t
        Link(head, "✕", self.hide, size=10).pack(side="right")
        head.bind("<ButtonPress-1>", self._grab)
        head.bind("<B1-Motion>", self._drag)
        st = tk.Frame(win, bg=SURFACE)
        st.pack(fill="x", padx=pad, pady=(int(2 * S), int(12 * S)))
        self.dot = tk.Label(st, text="●", bg=SURFACE, fg=FAINT, font=(FONT, 7))
        self.dot.pack(side="left")
        self.status = tk.Label(st, text="", bg=SURFACE, fg=MUTED, font=(FONT, 9))
        self.status.pack(side="left", padx=(int(4 * S), 0))
        self.ask_view = tk.Frame(win, bg=SURFACE)
        self.note_view = tk.Frame(win, bg=SURFACE)
        self._build_ask(pad)
        nv = self.note_view

        # The pad: a rounded grey well with the text inside it.
        ww, wh = self.w - 2 * pad, int(PAD_H * S)
        self._well = rounded(ww, wh, int(12 * S), WELL, SURFACE)
        well = tk.Label(nv, image=self._well, bg=SURFACE, bd=0)
        well.pack(padx=pad)
        inset = int(12 * S)
        self.text = tk.Text(well, wrap="word", relief="flat", bd=0, bg=WELL, fg=INK,
                            insertbackground=INK, insertwidth=max(1, int(1.5 * S)),
                            selectbackground=SELECT, selectforeground=INK, font=(FONT, 10),
                            padx=0, pady=0, undo=True, highlightthickness=0, spacing1=1, spacing2=3)
        self.text.place(x=inset, y=inset - int(2 * S), width=ww - 2 * inset, height=wh - 2 * inset)
        self.text.bind("<<Modified>>", self._modified)
        self.text.bind("<FocusIn>", lambda e: self._status())
        self.text.bind("<FocusOut>", lambda e: self._status())

        # Under the pad: word count, then Clear and Copy.
        foot = tk.Frame(nv, bg=SURFACE)
        foot.pack(fill="x", padx=(pad, pad - int(6 * S)), pady=(int(6 * S), 0))
        self.words = tk.Label(foot, text="", bg=SURFACE, fg=FAINT, font=(FONT, 8))
        self.words.pack(side="left")
        self.copy_all = Link(foot, "Copy", self._copy_all, font=SEMIBOLD, fg=INK)
        self.copy_all.pack(side="right")
        Link(foot, "Clear", self._clear).pack(side="right")

        # Recent dictations.
        rh = tk.Frame(nv, bg=SURFACE)
        rh.pack(fill="x", padx=pad, pady=(int(18 * S), int(4 * S)))
        tk.Label(rh, text="Recent", bg=SURFACE, fg=INK, font=(SEMIBOLD, 10)).pack(side="left")
        self.count = tk.Label(rh, text="", bg=SURFACE, fg=FAINT, font=(FONT, 9))
        self.count.pack(side="left", padx=(int(6 * S), 0))
        tk.Label(rh, text="Click to copy", bg=SURFACE, fg=FAINT, font=(FONT, 8)).pack(side="right")
        self.canvas = tk.Canvas(nv, bg=SURFACE, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True, padx=int(8 * S), pady=(0, int(10 * S)))
        self.rows = tk.Frame(self.canvas, bg=SURFACE)
        self._rows_id = self.canvas.create_window(0, 0, window=self.rows, anchor="nw")
        self.rows.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._rows_id, width=e.width))
        win.bind("<MouseWheel>", self._wheel)
        self.row_font = tkfont.Font(family=FONT, size=9)
        self._load()
        self._count_words()
        self.view = None
        self.show_view(view if (view != "ask" or ask_fn) else "note")

    # -- ask ---------------------------------------------------------------------------------------
    PLACEHOLDER = "Ask about your work"

    def _build_ask(self, pad):
        S, av = self.S, self.ask_view
        ww, wh = self.w - 2 * pad, int(40 * S)
        self._qwell = rounded(ww, wh, int(12 * S), WELL, SURFACE)
        qwell = tk.Label(av, image=self._qwell, bg=SURFACE, bd=0)
        qwell.pack(padx=pad)
        inset = int(12 * S)
        self.q = tk.Entry(qwell, relief="flat", bd=0, bg=WELL, fg=FAINT, insertbackground=INK,
                          insertwidth=max(1, int(1.5 * S)), selectbackground=SELECT, selectforeground=INK,
                          font=(FONT, 10), highlightthickness=0)
        self.q.place(x=inset, y=(wh - int(22 * S)) // 2, width=ww - 2 * inset, height=int(22 * S))
        self.q.insert(0, self.PLACEHOLDER)
        self.q.bind("<FocusIn>", self._q_focus)
        self.q.bind("<FocusOut>", self._q_blur)
        self.q.bind("<Return>", lambda e: self.ask())
        self.a = tk.Text(av, wrap="word", relief="flat", bd=0, bg=SURFACE, fg=INK, font=(FONT, 10), height=8,
                         padx=0, pady=0, highlightthickness=0, spacing1=1, spacing2=3, cursor="arrow",
                         selectbackground=SELECT, selectforeground=INK)
        self.a.pack(fill="x", padx=pad, pady=(int(14 * S), int(4 * S)))
        self._set_answer("Ask anything about your work: what you did, what was decided, where something "
                         "stands. Answers come from your own notes.", muted=True)
        self.src_head = tk.Label(av, text="", bg=SURFACE, fg=INK, font=(SEMIBOLD, 10), anchor="w")
        self.src_head.pack(fill="x", padx=pad, pady=(int(8 * S), int(2 * S)))
        self.srcs = tk.Frame(av, bg=SURFACE)
        self.srcs.pack(fill="both", expand=True, padx=int(8 * S), pady=(0, int(10 * S)))
        self._asking = False

    def _q_focus(self, _e=None):
        if self.q.cget("fg") == FAINT:
            self.q.delete(0, "end")
            self.q.config(fg=INK)

    def _q_blur(self, _e=None):
        if not self.q.get().strip():
            self.q.delete(0, "end")
            self.q.insert(0, self.PLACEHOLDER)
            self.q.config(fg=FAINT)

    def question(self):
        return "" if self.q.cget("fg") == FAINT else self.q.get().strip()

    def _set_answer(self, text, muted=False):
        self.a.config(state="normal")
        self.a.delete("1.0", "end")
        self.a.insert("1.0", text)
        lines = int(self.a.index("end-1c").split(".")[0])
        self.a.config(fg=MUTED if muted else INK, height=max(2, min(12, lines + len(text) // 52)), state="disabled")

    def ask(self):
        q = self.question()
        if not q or self._asking:
            return
        if not self.ask_fn:
            self._set_answer("Asking is not set up: add your notes folder as ask_folders in config.json.", True)
            return
        self._asking = True
        self._set_answer("Thinking...", muted=True)
        self._show_sources([], [])
        self.ask_fn(q, self._answered)

    def _answered(self, result):
        """Called on the Tk thread with ask()'s result."""
        self._asking = False
        if not self.win.winfo_exists():
            return
        if result.get("answer"):
            self._set_answer(result["answer"])
        else:
            self._set_answer(result.get("error") or "No answer came back.", muted=True)
        self._show_sources(result.get("sources") or [], result.get("used") or [])
        self.q.select_range(0, "end")

    def _show_sources(self, sources, used):
        for w in self.srcs.winfo_children():
            w.destroy()
        shown = [s for s in sources if s["n"] in used] or sources[:3]
        self.src_head.config(text="From your notes" if shown else "")
        S = self.S
        for src in shown[:5]:
            row = tk.Frame(self.srcs, bg=SURFACE, cursor="hand2")
            row.pack(fill="x")
            name = src["title"] + (f"  >  {src['heading']}" if src.get("heading") else "")
            t = tk.Label(row, text=name[:70], bg=SURFACE, fg=INK, font=(SEMIBOLD, 9), anchor="w", cursor="hand2")
            t.pack(fill="x", padx=int(10 * S), pady=(int(6 * S), 0))
            sn = tk.Label(row, text=src.get("snippet", "")[:140], bg=SURFACE, fg=MUTED, font=(FONT, 8), anchor="w",
                          justify="left", wraplength=int((SIZE[0] - 40) * S), cursor="hand2")
            sn.pack(fill="x", padx=int(10 * S), pady=(0, int(6 * S)))
            parts = (row, t, sn)

            def tint(colour, parts=parts):
                for w in parts:
                    w.config(bg=colour)

            def open_note(_e=None, path=src["path"]):
                threading.Thread(target=lambda: os.path.isfile(path) and os.startfile(path), daemon=True).start()

            for w in parts:
                w.bind("<Enter>", lambda e, f=tint: f(HOVER))
                w.bind("<Leave>", lambda e, f=tint: f(SURFACE))
                w.bind("<ButtonRelease-1>", open_note)

    def show_view(self, name):
        if name == self.view:
            return
        self.view = name
        for v in (self.ask_view, self.note_view):
            v.pack_forget()
        (self.ask_view if name == "ask" else self.note_view).pack(fill="both", expand=True)
        for n, t in self.tabs.items():
            t.config(fg=INK if n == name else FAINT)
        if self.visible:
            self._status()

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
        (self.q if self.view == "ask" else self.text).focus_set()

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
        for attr, val in ((33, 2), (34, BORDER), (20, 0 if self.light else 1)):  # corners, border, dark mode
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
        on = self.has_keyboard()
        self.dot.config(fg=GOOD if on else FAINT)
        if self.view == "ask":
            self.status.config(text="Type, or hold the dictation keys to ask out loud" if on
                               else "Click the question to ask")
        else:
            self.status.config(text="Dictation goes into this pad" if on else "Click the pad to dictate into it")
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
        """Put a dictation in at the cursor, with a space before it when it follows a word.
        On the Ask tab it goes into the question; into an empty question, it asks at once."""
        if not text:
            return
        if self.view == "ask":
            was_empty = not self.question()
            self._q_focus()
            if was_empty:
                self.q.delete(0, "end")
            elif not self.q.get().endswith(" "):
                text = " " + text
            self.q.insert("insert", text)
            if was_empty:
                self.ask()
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
