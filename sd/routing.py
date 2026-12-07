"""Choose an input path without treating lip correlation as speaker identity."""
import math


def choose_route(heard, stats, input_mode="auto"):
    """Return (mode, reason). Confidence comes from decoded speech, not loudness.

    Audio/lip correlation and percentile loudness vary with pronunciation, camera
    delay and mic gain. Neither can reliably identify who spoke or veto good audio.
    """
    if input_mode == "silent":
        return "lips", "silent input selected"
    lp, ns = stats.get("avg_logprob"), stats.get("no_speech")
    usable = (bool(heard.strip()) and lp is not None and ns is not None
              and math.isfinite(lp) and math.isfinite(ns) and lp >= -1.0 and ns < 0.6)
    if not usable:
        return ("none" if input_mode == "voice" else "lips"), "no reliable speech"
    if input_mode == "voice":
        return "voice", "voice input selected"
    if lp >= -0.65 and ns < 0.4:
        return "voice", "confident speech"
    return "voice+lips", "uncertain speech, check lip alternatives"
