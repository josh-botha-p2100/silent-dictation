"""Turn the model's all-caps guesses into a sentence.

- claude: Claude Haiku in the cloud (sd/claude.py). The smartest; used when a key is saved.
- ollama: a local LLM picks from the top guesses (not just the best one), prefers your
  names and terms, and fixes look-alike lip shapes (p/b/m, f/v, t/d/n). Thinking is off
  so it answers fast.
- basic: casing, "I", a full stop. Always available.
"auto" uses the first that works, in that order, and falls back down the list on any error.
"""
import json
import re
import time
import urllib.request


def basic(text, words=()):
    t = " ".join(text.lower().split())
    if not t:
        return ""
    t = re.sub(r"\bi('m|'ll|'ve|'d)?\b", lambda m: "I" + (m.group(1) or ""), t)
    for w in words:
        t = re.sub(rf"\b{re.escape(w.lower())}\b", w, t)
    t = t[0].upper() + t[1:]
    if t[-1] not in ".?!":
        t += "."
    return t


def ollama_running(url):
    try:
        with urllib.request.urlopen(url + "/api/tags", timeout=0.5) as r:
            return r.status == 200
    except Exception:
        return False


PROMPT = """You fix the output of a lip-reading model. Someone silently mouthed a short passage
in front of a webcam. Below are the model's top guesses, best first. They often contain words
that look alike on the lips (p/b/m, f/v, t/d/n, s/z, k/g).

Work out the most likely intended text. Mostly follow the first guess; borrow words from the
others only when they make clearly more sense. Change as little as possible and never add
ideas.

The person often uses these names and terms: {words}. The model has never seen them, so it
reads them as one or more ordinary words that sound or look similar (for example "pro jose"
for PyTorch). When a run of words sounds like one of these terms, replace the run with the term.

Return JSON {{"text": "..."}} in normal sentence case (not all capitals), with punctuation,
ending each sentence with . ? or !"""


def recase(text, words=()):
    """The LLM sometimes answers in capitals; put it back into sentence case."""
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c.isupper() for c in letters) / len(letters) < 0.6:
        return text
    t = text.lower()
    t = re.sub(r"\bi('m|'ll|'ve|'d)?\b", lambda m: "I" + (m.group(1) or ""), t)
    for w in words:
        t = re.sub(rf"\b{re.escape(w.lower())}\b", w, t)
    return re.sub(r"(^|[.?!]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)


def _chat(url, model, words, user, timeout, keep_alive, num_predict=None, stats=None):
    """One request to Ollama. Every request has the same system prompt and shape, so Ollama
    keeps the instructions cached between dictations. Timings go into `stats`."""
    options = {"temperature": 0}
    if num_predict:
        options["num_predict"] = num_predict
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "format": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        "options": options,
        "keep_alive": keep_alive,
        "messages": [
            {"role": "system", "content": PROMPT.format(words=", ".join(words) or "(none)")},
            {"role": "user", "content": user},
        ],
    }
    req = urllib.request.Request(
        url + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    if stats is not None:
        ms = lambda k: int(data.get(k, 0) / 1e6)  # noqa: E731
        stats.update(load_ms=ms("load_duration"), prompt_tokens=data.get("prompt_eval_count"),
                     prompt_ms=ms("prompt_eval_duration"), out_tokens=data.get("eval_count"),
                     out_ms=ms("eval_duration"))
    return data["message"]["content"]


def ollama(guesses, words, url, model, timeout, context="", keep_alive="4h", stats=None):
    listing = "\n".join(f"{i + 1}. {g.lower()}" for i, g in enumerate(guesses))
    user = f"Guesses:\n{listing}"
    if context:
        user += f"\n\nWhat they dictated just before (context only, do not repeat it): {context}"
    content = _chat(url, model, words, user, timeout, keep_alive, stats=stats)
    return finish(json.loads(content)["text"], words)


def finish(text, words=()):
    """Sentence case, "I", your names' capitals and a closing full stop, whatever wrote it."""
    text = recase(text.strip(), words)
    if text:
        text = re.sub(r"(^|[.?!]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
        text = re.sub(r"\bi('m|'ll|'ve|'d)?\b", lambda m: "I" + (m.group(1) or ""), text)
        for w in words:  # "sam" -> "Sam", "coreiq" -> "CoreIQ"
            text = re.sub(rf"\b{re.escape(w)}\b", w, text, flags=re.IGNORECASE)
    if text and text[-1] not in ".?!":
        text += "."
    return text


class Cleaner:
    def __init__(self, cfg):
        self.cfg = cfg
        self.last_stats = {}
        from .claude import Claude

        self.claude = Claude(cfg["claude_model"], cfg["claude_effort"], cfg["claude_timeout_s"])
        self.auto = cfg["cleanup"] == "auto"
        self.mode = cfg["cleanup"]
        self.refresh()

    def refresh(self):
        """In auto mode: Claude if a key is saved, else Ollama if it is running, else basic.
        Checked before each dictation, so adding a key takes effect without a restart."""
        if self.auto:
            if self.claude.available():
                if self.mode == "ollama":
                    self.unload()  # Claude took over: give the local AI's 3 GB back
                self.mode = "claude"
            elif ollama_running(self.cfg["ollama_url"]):
                self.mode = "ollama"
            else:
                self.mode = "basic"
        return self.mode

    def _keep(self, keep_alive, timeout=120):
        body = json.dumps({"model": self.cfg["ollama_model"], "keep_alive": keep_alive}).encode()
        req = urllib.request.Request(self.cfg["ollama_url"] + "/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=timeout).read()

    def warm(self):
        """Get the clean-up ready at start. Claude: load the library and connect. Ollama: load
        the LLM and keep it loaded while dictation is on (reloading it mid-read made a 3 s
        sentence take 20 s: the load and the lip model fought over the CPU)."""
        mode = self.refresh()
        if mode == "claude":
            try:
                self.claude.connect()
            except Exception as e:
                print(f"[cleanup] could not reach Claude: {e}")
        elif mode == "ollama":
            try:
                self._keep(self.cfg["ollama_keep_alive"])
            except Exception as e:
                print(f"[cleanup] could not warm {self.cfg['ollama_model']}: {e}")

    def prime(self):
        """At key press: a one-word request with the real instructions. It pulls the LLM back
        into memory if Windows paged it out (it happens on a PC low on memory) and keeps the
        instructions cached, so the real clean-up after you let go is about 2 s."""
        mode = self.refresh()
        if mode == "claude":
            try:
                return {"total_ms": self.claude.connect()}  # reopen the connection while you mouth
            except Exception as e:
                return {"error": str(e)[:120]}
        if mode != "ollama":
            return None
        stats = {}
        t = time.perf_counter()
        try:
            _chat(self.cfg["ollama_url"], self.cfg["ollama_model"], self.cfg["words"], "Guesses:\n1. hello",
                  60, self.cfg["ollama_keep_alive"], num_predict=1, stats=stats)
        except Exception as e:
            print(f"[cleanup] prime failed: {e}")
        stats["total_ms"] = int((time.perf_counter() - t) * 1000)
        return stats

    def unload(self):
        """Free the local LLM's memory (dictation turning off, or Claude taking over)."""
        if ollama_running(self.cfg["ollama_url"]):
            try:
                self._keep(0, timeout=5)
            except Exception:
                pass

    # ---- voice --------------------------------------------------------------------------
    def polish(self, text):
        """Voice: local rules, then OpenWhispr's clean-up through Claude. Keeps your words if
        Claude fails or replies with something far longer than you said."""
        from .textclean import apply_words, clean_local, too_long

        words = self.cfg["words"]
        local = apply_words(clean_local(text), words)
        self.last_stats = {}
        if not local:
            return ""
        if self.refresh() == "claude":
            try:
                out = self.claude.polish(local, words, stats=self.last_stats)
                if too_long(out, local):
                    self.last_stats["guard"] = "reply rejected, kept your words"
                    return local
                return apply_words(out, words)
            except Exception as e:
                self.last_stats["claude_error"] = f"{type(e).__name__}: {e}"[:200]
        return local

    def fuse(self, audio_text, guesses, context=""):
        """Noisy room: what the mic heard plus what the lips said, combined by Claude."""
        from .textclean import apply_words, clean_local, too_long

        words = self.cfg["words"]
        guesses = [g for g in guesses if not self.stuck(g)]
        self.last_stats = {}
        if self.refresh() == "claude" and (audio_text or guesses):
            try:
                out = self.claude.fuse(audio_text, guesses, words, stats=self.last_stats)
                base = max([audio_text or ""] + guesses, key=len)
                if not too_long(out, base):
                    return apply_words(out, words)
                self.last_stats["guard"] = "reply rejected"
            except Exception as e:
                self.last_stats["claude_error"] = f"{type(e).__name__}: {e}"[:200]
        if audio_text:
            return apply_words(clean_local(audio_text), words)
        return self(guesses, context)

    @staticmethod
    def stuck(guess):
        """The model sometimes loops ("IT'S IT'S IT'S IT'S") when it cannot read anything."""
        w = guess.split()
        return len(w) >= 3 and max(w.count(x) for x in set(w)) / len(w) >= 0.6

    def __call__(self, guesses, context=""):
        guesses = [g for g in guesses if not self.stuck(g)]
        if not guesses:
            return ""
        words = self.cfg["words"]
        self.refresh()
        if self.mode == "none":
            return guesses[0]
        self.last_stats = {}
        mode = self.mode
        if mode == "claude":
            try:
                return finish(self.claude.clean(guesses, words, context, stats=self.last_stats), words)
            except Exception as e:
                self.last_stats["claude_error"] = f"{type(e).__name__}: {e}"[:200]
                print(f"[cleanup] Claude failed ({type(e).__name__}: {e}); trying the local AI")
                mode = "ollama" if ollama_running(self.cfg["ollama_url"]) else "basic"
        if mode == "ollama":
            try:
                return ollama(
                    guesses, words, self.cfg["ollama_url"], self.cfg["ollama_model"],
                    self.cfg["ollama_timeout_s"], context, self.cfg["ollama_keep_alive"],
                    stats=self.last_stats,
                )
            except Exception as e:
                print(f"[cleanup] Ollama failed ({e}); using basic")
        return basic(guesses[0], words)
