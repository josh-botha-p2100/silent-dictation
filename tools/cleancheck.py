"""Times the Ollama clean-up on sample lip-reading guesses (no camera, no model).

    .venv\\Scripts\\python.exe tools\\cleancheck.py [--model qwen3:4b]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sd.cleanup import basic, ollama, ollama_running  # noqa: E402
from sd.config import load  # noqa: E402

SAMPLES = [
    # Look-alike lip shapes (m/b/p, f/v) and a term the model has never seen.
    ["I'LL SEND IT TO SAM AFTER THE NEETING", "I'LL SEND IT TO SAM AFTER THE MEETING",
     "I'LL SEND IT TO MY SON AFTER THE MEETING"],
    ["CAN YOU OPEN CORE EYE KEW", "CAN YOU OPEN COURT I Q", "CAN YOU OPEN THE CORE"],
    ["WHAT TIME IS THE BEETING TOMORROW", "WHAT TIME IS THE MEETING TOMORROW", "WHAT TIME IS THE PEOPLE TOMORROW"],
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    cfg = load()
    model = a.model or cfg["ollama_model"]
    if not ollama_running(cfg["ollama_url"]):
        print("Ollama is not running at", cfg["ollama_url"])
        return
    words = cfg["words"] + ["Sam", "CoreIQ"]
    # First call loads the model into memory; time it separately.
    t = time.perf_counter()
    ollama(SAMPLES[0], words, cfg["ollama_url"], model, 120)
    print(f"{model}: first call (load) {time.perf_counter() - t:.1f} s")
    for g in SAMPLES:
        t = time.perf_counter()
        out = ollama(g, words, cfg["ollama_url"], model, 120)
        print(f"  {time.perf_counter() - t:.1f} s  {g[0]!r} -> {out!r}   (basic: {basic(g[0], words)!r})")


if __name__ == "__main__":
    main()
