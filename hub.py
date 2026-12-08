"""Silent Dictation home window: turn dictation on and off, record training sentences, teach
the model your lips, and see where each one is. Opened from the desktop icon."""
import ctypes
import json
import os
import subprocess
import sys
import time
import tkinter as tk
import urllib.request

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass

from sd import claude, runstate  # noqa: E402
from sd.config import ROOT, load  # noqa: E402
from sd.trainplan import ensure_prompts, progress as take_progress  # noqa: E402

PYW = os.path.join(ROOT, ".venv", "Scripts", "pythonw.exe")
TRAIN = os.path.join(ROOT, "training")
LABELS = os.path.join(TRAIN, "labels.jsonl")
PROMPTS = os.path.join(TRAIN, "prompts.txt")
RESULT = os.path.join(TRAIN, "result.json")
LOG = os.path.join(ROOT, "dictate.log")
ICON = os.path.join(ROOT, "assets", "icon.ico")
NO_WINDOW = 0x08000000
NEW_CONSOLE = 0x00000010
MIN_CLIPS = 30

BG, CARD, INK, MUTED, LINE, TRACK = "#f4f5f7", "#ffffff", "#15171a", "#6b7280", "#e5e7eb", "#eceef1"
ON, OFF, BUSY = "#1f9d55", "#9aa0a6", "#3b82f6"
FONT = "Segoe UI Variable Text"
FONT_D = "Segoe UI Variable Display"


def count_lines(path):
    try:
        with open(path, encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
    except OSError:
        return 0


def ollama_up(url):
    try:
        with urllib.request.urlopen(url + "/api/tags", timeout=0.3) as r:
            return r.status == 200
    except Exception:
        return False


class Button(tk.Canvas):
    """A rounded, flat button drawn on a canvas (Tk's own buttons look dated)."""

    def __init__(self, parent, text, command, s, primary=True, width=150):
        h = int(38 * s)
        w = int(width * s)
        super().__init__(parent, width=w, height=h, bg=CARD, highlightthickness=0, bd=0, cursor="hand2")
        self.command, self.primary, self.enabled = command, primary, True
        self.s, self.w, self.h = s, w, h
        self.shape = self._round(1, 1, w - 1, h - 1, int(10 * s))
        self.label = self.create_text(w // 2, h // 2, text=text, font=(FONT, 10, "bold" if primary else "normal"))
        self.bind("<Enter>", lambda e: self._paint(hover=True))
        self.bind("<Leave>", lambda e: self._paint())
        self.bind("<Button-1>", lambda e: self.enabled and self.command())
        self._paint()

    def _round(self, x1, y1, x2, y2, r):
        pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
               x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
        return self.create_polygon(pts, smooth=True, outline="")

    def _paint(self, hover=False):
        if not self.enabled:
            fill, fg, edge = TRACK, "#a3a8b0", TRACK
        elif self.primary:
            fill, fg, edge = ("#2a2d33" if hover else INK), "#ffffff", INK
        else:
            fill, fg, edge = ("#eef0f3" if hover else CARD), INK, LINE
        self.itemconfigure(self.shape, fill=fill, outline=edge)
        self.itemconfigure(self.label, fill=fg)
        self.configure(cursor="hand2" if self.enabled else "arrow")

    def set(self, text=None, enabled=None):
        if text is not None:
            self.itemconfigure(self.label, text=text)
        if enabled is not None:
            self.enabled = enabled
        self._paint()


class Bar(tk.Canvas):
    """A thin progress track that fills the card's width."""

    def __init__(self, parent, s):
        self.w, self.h = 10, int(6 * s)
        self.frac, self.color = 0.0, INK
        super().__init__(parent, width=self.w, height=self.h, bg=CARD, highlightthickness=0, bd=0)
        self.track = self.create_rectangle(0, 0, self.w, self.h, fill=TRACK, outline="")
        self.fill = self.create_rectangle(0, 0, 0, self.h, fill=INK, outline="")
        self.bind("<Configure>", self._resize)

    def _resize(self, e):
        self.w = e.width
        self.coords(self.track, 0, 0, self.w, self.h)
        self._draw()

    def _draw(self):
        self.coords(self.fill, 0, 0, int(self.w * self.frac), self.h)
        self.itemconfigure(self.fill, fill=self.color)

    def set(self, frac, color=INK):
        self.frac, self.color = max(0.0, min(1.0, frac)), color
        self._draw()


class Hub:
    def __init__(self):
        self.cfg = load()
        self.root = tk.Tk()
        self.root.title("Silent Dictation")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)
        if os.path.isfile(ICON):
            self.root.iconbitmap(ICON)
        s = self.s = self.root.winfo_fpixels("1i") / 96.0
        pad = int(20 * s)

        head = tk.Frame(self.root, bg=BG)
        head.pack(fill="x", padx=pad, pady=(pad, int(4 * s)))
        tk.Label(head, text="Silent Dictation", bg=BG, fg=INK, font=(FONT_D, 18, "bold")).pack(anchor="w")
        self.sub = tk.Label(head, text="", bg=BG, fg=MUTED, font=(FONT, 10))
        self.sub.pack(anchor="w")

        # Dictation
        c = self.card("Dictation")
        row = tk.Frame(c, bg=CARD)
        row.pack(fill="x")
        self.d_dot = tk.Canvas(row, width=int(10 * s), height=int(10 * s), bg=CARD, highlightthickness=0)
        self.d_dot.pack(side="left", padx=(0, int(8 * s)))
        self.d_dot_id = self.d_dot.create_oval(0, 0, int(10 * s), int(10 * s), fill=OFF, outline="")
        self.d_state = tk.Label(row, text="Off", bg=CARD, fg=INK, font=(FONT, 12, "bold"))
        self.d_state.pack(side="left")
        self.d_btn = Button(row, "Turn on", self.toggle_dictation, s, width=110)
        self.d_btn.pack(side="right")
        self.d_info = tk.Label(c, bg=CARD, fg=MUTED, font=(FONT, 10), justify="left", anchor="w")
        self.d_info.pack(fill="x", pady=(int(10 * s), 0))
        self.m_row = tk.Frame(c, bg=CARD)
        self.m_text = tk.Label(self.m_row, bg=CARD, fg=INK, font=(FONT, 10), anchor="w")
        self.m_text.pack(side="left")
        self.m_btn = Button(self.m_row, "Use my model", self.switch_model, s, primary=False, width=170)
        self.m_btn.pack(side="right")
        c_row = tk.Frame(c, bg=CARD)
        c_row.pack(fill="x", pady=(int(12 * s), 0))
        self.c_text = tk.Label(c_row, bg=CARD, fg=INK, font=(FONT, 10), anchor="w", justify="left")
        self.c_text.pack(side="left")
        self.c_btn = Button(c_row, "Connect Claude", self.claude_button, s, primary=False, width=150)
        self.c_btn.pack(side="right")
        # The capsule on screen: always, only while dictating, or never. Applies within 2 s.
        p_row = tk.Frame(c, bg=CARD)
        p_row.pack(fill="x", pady=(int(12 * s), 0))
        self.p_text = tk.Label(p_row, bg=CARD, fg=INK, font=(FONT, 10), anchor="w", justify="left")
        self.p_text.pack(side="left")
        self.p_btn = Button(p_row, "Change", self.cycle_pill, s, primary=False, width=180)
        self.p_btn.pack(side="right")

        # Training recordings
        c = self.card("1. Record sentences")
        self.r_text = tk.Label(c, bg=CARD, fg=INK, font=(FONT, 11), anchor="w")
        self.r_text.pack(fill="x")
        self.r_bar = Bar(c, s)
        self.r_bar.pack(pady=(int(8 * s), int(6 * s)), fill="x")
        self.r_hint = tk.Label(c, bg=CARD, fg=MUTED, font=(FONT, 10), anchor="w", justify="left")
        self.r_hint.pack(fill="x")
        row = tk.Frame(c, bg=CARD)
        row.pack(fill="x", pady=(int(12 * s), 0))
        self.r_btn = Button(row, "Record", self.record, s, width=110)
        self.r_btn.pack(side="left")
        Button(row, "Edit sentences", lambda: (ensure_prompts(), os.startfile(PROMPTS)), s, primary=False, width=140).pack(
            side="left", padx=(int(8 * s), 0))

        # Teaching
        c = self.card("2. Teach it your lips")
        self.t_text = tk.Label(c, bg=CARD, fg=INK, font=(FONT, 11), anchor="w", justify="left")
        self.t_text.pack(fill="x")
        self.t_bar = Bar(c, s)
        self.t_bar.pack(pady=(int(8 * s), int(6 * s)), fill="x")
        self.t_hint = tk.Label(c, bg=CARD, fg=MUTED, font=(FONT, 10), anchor="w", justify="left")
        self.t_hint.pack(fill="x")
        row = tk.Frame(c, bg=CARD)
        row.pack(fill="x", pady=(int(12 * s), 0))
        self.t_btn = Button(row, "Start teaching", self.teach, s, width=140)
        self.t_btn.pack(side="left")

        foot = tk.Frame(self.root, bg=BG)
        foot.pack(fill="x", padx=pad, pady=(int(4 * s), pad))
        link = tk.Label(foot, text="Open folder", bg=BG, fg=MUTED, font=(FONT, 10, "underline"), cursor="hand2")
        link.pack(side="left")
        link.bind("<Button-1>", lambda e: os.startfile(ROOT))
        self.was_teaching = False
        self.pending = None
        self.refresh()
        self.center()

    def card(self, title):
        s = self.s
        outer = tk.Frame(self.root, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        outer.pack(fill="x", padx=int(20 * s), pady=int(6 * s))
        inner = tk.Frame(outer, bg=CARD)
        inner.pack(fill="x", padx=int(16 * s), pady=int(14 * s))
        tk.Label(inner, text=title, bg=CARD, fg=MUTED, font=(FONT, 9, "bold")).pack(anchor="w",
                                                                                     pady=(0, int(8 * s)))
        return inner

    def center(self):
        self.root.update_idletasks()
        w, h = self.root.winfo_width(), self.root.winfo_height()
        x = (self.root.winfo_screenwidth() - w) // 2
        y = (self.root.winfo_screenheight() - h) // 3
        self.root.geometry(f"+{x}+{y}")

    # ---- actions ----------------------------------------------------------------------
    def launch(self, script, console=False):
        if console:
            return subprocess.Popen(["cmd", "/c", script], cwd=ROOT, creationflags=NEW_CONSOLE)
        log = open(LOG, "a", encoding="utf-8")
        env = dict(os.environ, PYTHONUTF8="1")
        return subprocess.Popen([PYW, script], cwd=ROOT, stdout=log, stderr=log, env=env, creationflags=NO_WINDOW)

    def toggle_dictation(self):
        if runstate.running("dictate"):
            runstate.request_stop("dictate")
            self.pending = ("off", time.time())
        else:
            self.launch("dictate.py")
            self.pending = ("on", time.time())
        self._update()

    def claude_button(self):
        if claude.get_key():
            claude.delete_key()
            self._update()
        else:
            self.connect_dialog()

    def connect_dialog(self):
        """Paste an Anthropic API key; it is checked, then kept in Windows Credential Manager."""
        s = self.s
        win = tk.Toplevel(self.root)
        win.title("Connect Claude")
        win.configure(bg=CARD)
        win.resizable(False, False)
        win.transient(self.root)
        if os.path.isfile(ICON):
            win.iconbitmap(ICON)
        pad = int(18 * s)
        box = tk.Frame(win, bg=CARD)
        box.pack(padx=pad, pady=pad)
        tk.Label(box, text="Connect Claude for smarter clean-up", bg=CARD, fg=INK,
                 font=(FONT_D, 13, "bold")).pack(anchor="w")
        tk.Label(box, bg=CARD, fg=MUTED, font=(FONT, 10), justify="left", wraplength=int(400 * s),
                 text="Paste an API key from platform.claude.com (Settings, API keys). Only the "
                      "lip model's text guesses are sent; video never leaves this PC. The key is "
                      "kept in Windows Credential Manager for this app only.").pack(anchor="w", pady=(int(6 * s), int(12 * s)))
        entry = tk.Entry(box, show="•", width=44, font=(FONT, 11), relief="solid", bd=1)
        entry.pack(fill="x", ipady=int(4 * s))
        entry.focus_set()
        note = tk.Label(box, text="", bg=CARD, fg=MUTED, font=(FONT, 10), anchor="w", wraplength=int(400 * s),
                        justify="left")
        note.pack(fill="x", pady=(int(8 * s), 0))
        row = tk.Frame(box, bg=CARD)
        row.pack(fill="x", pady=(int(12 * s), 0))

        def save():
            key = entry.get().strip()
            if not key:
                note.config(text="Paste the key first.", fg="#b7791f")
                return
            note.config(text="Checking the key...", fg=MUTED)
            win.update_idletasks()
            try:
                import anthropic

                anthropic.Anthropic(api_key=key, timeout=10.0, max_retries=0).models.retrieve(
                    self.cfg["claude_model"])
            except Exception as e:
                name = type(e).__name__
                msg = ("That key was not accepted." if "Authentication" in name or "Permission" in name
                       else f"Could not check the key ({name}).")
                note.config(text=msg, fg="#d93025")
                return
            claude.set_key(key)
            entry.delete(0, "end")
            win.destroy()
            self._update()

        Button(row, "Connect", save, s, width=110).pack(side="right")
        Button(row, "Cancel", win.destroy, s, primary=False, width=100).pack(side="right", padx=(0, int(8 * s)))
        entry.bind("<Return>", lambda e: save())
        win.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - win.winfo_width()) // 2
        y = self.root.winfo_rooty() + int(80 * s)
        win.geometry(f"+{x}+{y}")
        win.grab_set()

    def switch_model(self):
        """Flip between the standard model and yours; dictation reloads if it is on."""
        path = os.path.join(ROOT, "config.json")
        try:
            with open(path, encoding="utf-8") as f:
                conf = json.load(f)
        except (OSError, ValueError):
            conf = {}
        mine = "josh" in conf.get("model_config", "")
        conf["model_config"] = "configs/LRS3_V_WER19.1.ini" if mine else "configs/josh.ini"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(conf, f, indent=2)
        if runstate.running("dictate"):
            self.restart_dictation()
            self.pending = ("on", time.time())
        self._update()

    PILL_MODES = ("always", "dictating", "never")
    PILL_WORDS = {"always": "Always on screen", "dictating": "Only while dictating", "never": "Hidden"}

    def cycle_pill(self):
        """Always -> only while dictating -> hidden -> always. Running dictation picks it up."""
        path = os.path.join(ROOT, "config.json")
        try:
            with open(path, encoding="utf-8") as f:
                conf = json.load(f)
        except (OSError, ValueError):
            conf = {}
        now = conf.get("show_pill", self.cfg.get("show_pill", "always"))
        i = self.PILL_MODES.index(now) if now in self.PILL_MODES else 0
        conf["show_pill"] = self.PILL_MODES[(i + 1) % len(self.PILL_MODES)]
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(conf, f, indent=2)
        os.replace(tmp, path)
        self._update()

    def restart_dictation(self):
        """After teaching, reload dictation so it uses the new model."""
        runstate.request_stop("dictate")

        def start_when_stopped(tries=0):
            if runstate.running("dictate") and tries < 20:
                self.root.after(500, start_when_stopped, tries + 1)
            else:
                self.launch("dictate.py")
                self.pending = ("on", time.time())

        self.root.after(500, start_when_stopped)

    def record(self):
        if not runstate.running("record"):
            self.launch("train_record.py")

    def teach(self):
        if not runstate.running("teach"):
            self.launch("start-finetune.cmd", console=True)
            self.t_btn.set("Teaching", enabled=False)

    # ---- state ------------------------------------------------------------------------
    def refresh(self):
        self._update()
        self.root.after(1000, self.refresh)

    def _update(self):
        self.cfg = load()
        mode = self.cfg.get("show_pill", "always")
        self.p_text.config(text="Pill: " + self.PILL_WORDS.get(mode, self.PILL_WORDS["always"]))
        nxt = self.PILL_MODES[(self.PILL_MODES.index(mode) + 1) % 3] if mode in self.PILL_MODES else "dictating"
        self.p_btn.set({"always": "Show always", "dictating": "Only while dictating", "never": "Hide"}[nxt])
        # Dictation
        on = runstate.running("dictate")
        ready = bool(on and (runstate.read_json("dictate") or {}).get("pid") == on)
        if self.pending and (time.time() - self.pending[1] > 40
                             or (self.pending[0] == "on" and ready)
                             or (self.pending[0] == "off" and not on)):
            self.pending = None
        self.d_dot.itemconfigure(self.d_dot_id, fill=ON if ready else (BUSY if on else OFF))
        self.d_state.config(text="On" if ready else ("Starting, about 15 s" if on else "Off"))
        if self.pending:
            self.d_btn.set("Starting" if self.pending[0] == "on" else "Turning off", enabled=False)
        else:
            self.d_btn.set("Turn off" if on else "Turn on", enabled=True)
        mine = "josh" in self.cfg.get("model_config", "")
        self.d_info.config(text="Hold Ctrl+Alt and speak or mouth, or double-tap to lock on.")
        if claude.get_key():
            self.sub.config(text="Mouth it, it types. Video stays on this PC; text guesses go to Claude.")
            self.c_text.config(text="Clean-up: Claude Haiku (cloud, text only)")
            self.c_btn.set("Disconnect")
        else:
            self.sub.config(text="Mouth it, it types. Everything stays on this PC.")
            local = "local AI" if ollama_up(self.cfg["ollama_url"]) else "basic (Ollama not running)"
            self.c_text.config(text=f"Clean-up: {local}")
            self.c_btn.set("Connect Claude")
        if self.cfg.get("show_model_switch") and os.path.isfile(os.path.join(ROOT, "configs", "josh.ini")):
            if not self.m_row.winfo_ismapped():
                self.m_row.pack(fill="x", pady=(int(12 * self.s), 0))
            self.m_text.config(text="Using your trained model" if mine else "Using the standard model")
            self.m_btn.set("Use standard model" if mine else "Use my model",
                           enabled=not self.pending and not runstate.running("teach"))
        elif self.m_row.winfo_ismapped():
            self.m_row.pack_forget()

        # Recordings
        n_done, n_all, n_angled = take_progress()
        recording = runstate.running("record")
        self.r_text.config(text=f"{n_done} of {n_all} takes recorded ({n_angled} with your head turned)")
        self.r_bar.set(n_done / max(1, n_all), ON if n_done >= MIN_CLIPS else INK)
        if recording:
            self.r_hint.config(text="The recording window is open: hold Space, mouth it, let go.")
        elif n_done < MIN_CLIPS:
            self.r_hint.config(text=f"Do at least {MIN_CLIPS}, 100+ is better. About 10 s each.")
        elif n_angled == 0:
            self.r_hint.config(text="Next: the same idea with your head turned a little, the way you work.")
        else:
            self.r_hint.config(text="Enough to teach. More recordings, at more angles, make it better.")
        self.r_btn.set("Recording" if recording else ("Record more" if n_done else "Record"),
                       enabled=not recording)

        # Teaching
        teaching = runstate.running("teach")
        prog = runstate.read_json("teach") or {}
        result = None
        try:
            with open(RESULT, encoding="utf-8") as f:
                result = json.load(f)
        except (OSError, ValueError):
            pass
        if teaching:
            self.was_teaching = True
            if prog.get("stage") == "training" and prog.get("total"):
                frac = prog["done"] / prog["total"]
                eta = prog.get("eta_min")
                self.t_text.config(text=f"Teaching: round {prog['round']} of {prog['rounds']}")
                self.t_bar.set(frac, BUSY)
                self.t_hint.config(text=(f"About {eta} min left. The PC stays usable." if eta is not None
                                         else "Working... the PC stays usable."))
            else:
                self.t_text.config(text="Teaching: getting started")
                self.t_bar.set(0.02, BUSY)
                self.t_hint.config(text=prog.get("note") or "Testing the standard model first.")
            self.t_btn.set("Teaching", enabled=False)
        else:
            if self.was_teaching:
                self.was_teaching = False
                if result and result.get("switched") and runstate.running("dictate"):
                    self.restart_dictation()
            if result and result.get("outcome") == "improved":
                self.t_text.config(text=f"Your model: {result['best_wer']:.0%} of words wrong "
                                        f"(standard: {result['base_wer']:.0%})")
                self.t_bar.set(1.0, ON)
                self.t_hint.config(text=f"Taught on {result['clips']} recordings, {result['at']}. "
                                        "Record more and teach again to improve it.")
            elif prog.get("stage") == "done" and prog.get("note"):
                self.t_text.config(text="Not taught yet")
                self.t_bar.set(0)
                self.t_hint.config(text=prog["note"])
            else:
                self.t_text.config(text="Not taught yet")
                self.t_bar.set(0)
                self.t_hint.config(text="Takes about an hour on this PC. It only switches to your "
                                        "model if it reads you better.")
            self.t_btn.set("Teach again" if result else "Start teaching",
                           enabled=n_done >= MIN_CLIPS and not recording)

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    os.chdir(ROOT)
    if not runstate.claim("hub"):
        sys.exit(0)
    Hub().run()
