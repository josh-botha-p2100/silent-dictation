"""Claude Haiku clean-up on real lip-reading misreads, with timing and token use.
Needs a key saved through the home window (Connect Claude).

    .venv\\Scripts\\python.exe tools\\claudecheck.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sd.claude import Claude, get_key  # noqa: E402
from sd.cleanup import finish  # noqa: E402
from sd.config import load  # noqa: E402

SAMPLES = [
    ("test test does this work correctly",
     ["AND TESTS AND TESTS NEED TO WORK ON CORRECTLY", "AND TESTS AND TESTS NEED TO WORK ON DIRECTLY",
      "AND TEST TESTS AND TESTS NEED TO WORK ON CORRECTLY", "AND TESTS AND TESTS THAT NEED TO WORK ON CORRECTLY"]),
    ("i'll send it to sam after the meeting",
     ["I WAS GOING TO MAKE IT OVER A LITTLE BIT", "I'LL SEND IT TO SAM OVER AT THE MEETING",
      "I'LL SEND IT TO SAM AFTER THE MEETING"]),
    ("can we move the meeting to thursday",
     ["CAN WE MOVE THE MEETING TO THIRTY", "CAN WE MOVE THE MEETINGS TO THE", "CAN WE MOVE THE MEETING TO THURSDAY"]),
    ("can you open coreiq", ["CAN YOU OPEN CORE EYE KEW", "CAN YOU OPEN COURT I Q", "CAN YOU OPEN THE CORE"]),
    ("thanks that works for me", ["THANKS THAT WORKS FOR ME"]),
    ("(unknown, a real dictation)", ["LET'S ADD A SECOND SET TO THIS WORK", "LET'S ADD A SECOND TO THIS LET'S WORK"]),
]


def main():
    cfg = load()
    if not get_key():
        print("No Claude key saved. Open the home window and press Connect Claude.")
        return
    c = Claude(cfg["claude_model"], cfg["claude_effort"], cfg["claude_timeout_s"])
    total_in = total_out = 0
    for truth, guesses in SAMPLES:
        stats = {}
        t = time.perf_counter()
        out = finish(c.clean(guesses, cfg["words"], stats=stats), cfg["words"])
        total_in += stats["in_tokens"]
        total_out += stats["out_tokens"]
        print(f"{time.perf_counter() - t:4.1f} s  said: {truth}\n         read: {guesses[0]}\n         got:  {out}")
    cost = total_in / 1e6 * 0.10 + total_out / 1e6 * 0.50
    print(f"\n{len(SAMPLES)} calls, {total_in} tokens in, {total_out} out, about US${cost:.5f} at Haiku 5.5 prices")


if __name__ == "__main__":
    main()
