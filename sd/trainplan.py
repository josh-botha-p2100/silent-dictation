"""The training session's list of takes: every (sentence, where to look) pair, in order.
Round 1 = prompts.txt at the camera; round 2 = prompts2.txt at mixed angles; round 3 =
prompts.txt again at angles. Light on purpose: the home window imports it."""
import json
import os

from .config import ROOT

TRAIN = os.path.join(ROOT, "training")
LABELS = os.path.join(TRAIN, "labels.jsonl")


def ensure_prompts():
    """Your sentence lists are your own (and not in git). The first time, start them from the
    example lists, then edit them to the things you actually say."""
    import shutil

    for name in ("prompts.txt", "prompts2.txt"):
        mine = os.path.join(TRAIN, name)
        example = os.path.join(TRAIN, name.replace(".txt", ".example.txt"))
        if not os.path.isfile(mine) and os.path.isfile(example):
            shutil.copyfile(example, mine)


def _read(name):
    p = os.path.join(TRAIN, name)
    if not os.path.isfile(p):
        p = p.replace(".txt", ".example.txt")
    if not os.path.isfile(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [s.strip() for s in f if s.strip()]


def plan():
    p1, p2 = _read("prompts.txt"), _read("prompts2.txt")
    items = [(s, "camera") for s in p1]
    cycle2 = ["left", "right", "screen", "camera"]
    items += [(s, cycle2[k % 4]) for k, s in enumerate(p2)]
    cycle3 = ["screen", "left", "right"]
    items += [(s, cycle3[k % 3]) for k, s in enumerate(p1)]
    return items


def records():
    if not os.path.isfile(LABELS):
        return []
    with open(LABELS, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def progress():
    """(takes done that are in the plan, takes in the plan, takes at an angle)."""
    items = plan()
    wanted = set(items)
    recs = records()
    done = {(r["text"], r.get("look", "camera")) for r in recs}
    angled = sum(1 for r in recs if r.get("look", "camera") != "camera")
    return len(done & wanted), len(items), angled
