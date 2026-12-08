"""Ask a question about your notes from the command line, or from another app.

    .venv\\Scripts\\python.exe ask.py "what did I decide about the tray app?"
    .venv\\Scripts\\python.exe ask.py --json "what did I do yesterday?"

--json prints one JSON object for another app to read (the tray app does):
    {"answer": "...", "sources": [{"n", "title", "heading", "path", "snippet"}], "used": [n],
     "ms": {"search", "claude", "total"}}
or, when it cannot answer: {"error": "<one sentence>", "answer": "", "sources": [...]}.
Exit code 0 when there is an answer, 1 otherwise. See sd/ask.py for how it searches.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main(argv):
    as_json = "--json" in argv
    question = " ".join(a for a in argv if a != "--json").strip()
    os.chdir(ROOT)
    from sd.ask import ask_running_app

    # The running Silent Dictation answers in 1 to 3 s; a cold process first loads Claude's
    # library (16 s on 8 Dec), so it is only the fallback.
    result = ask_running_app(question) if question else None
    if result is None:
        try:
            from sd.ask import Asker
            from sd.config import load

            result = Asker(load()).ask(question)
        except Exception as e:  # never a traceback on another app's stdout
            result = {"error": f"Asking failed ({type(e).__name__}: {e}).", "answer": "", "sources": []}
    ok = bool(result.get("answer")) and not result.get("error")
    if as_json:
        sys.stdout.reconfigure(encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False))
        return 0 if ok else 1
    if result.get("error"):
        print(result["error"])
    if result.get("answer"):
        print(result["answer"])
    for s in result.get("sources", [])[:5]:
        mark = "*" if s["n"] in result.get("used", []) else " "
        print(f" {mark} [{s['n']}] {s['title']}" + (f" > {s['heading']}" if s.get("heading") else ""))
    ms = result.get("ms") or {}
    if ms:
        print(f"   ({ms.get('total', ms.get('search'))} ms)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
