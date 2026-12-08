"""Settings for Silent Dictation. Defaults live here; config.json (gitignored) overrides them."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULTS = {
    # Hold these keys to mouth words, release to paste. Double-tap to lock on, double-tap
    # again to paste. Esc cancels. Ctrl+Win is the usual default of other dictation apps
    # (Wispr Flow), so this uses Ctrl+Alt.
    "hotkey": ["ctrl", "alt"],
    "tap_ms": 250,  # shorter than this is a tap, longer is a hold
    "double_tap_ms": 400,  # the second tap must come within this
    # Fix last: opens a box to correct the last lip-read take and keep it as training data.
    # An empty list turns it off.
    "fix_hotkey": ["ctrl", "alt", "f"],
    # Camera. It opens on each press and closes as soon as watching ends (0 s). Raise
    # this to keep it open a while for faster starts (the camera light stays on).
    "camera_index": 0,
    # 1280x720 gives the lip model twice the detail of 640x480 on the mouth (the camera does
    # 1080p at 30 fps too, but 720p keeps memory per clip reasonable).
    "camera_width": 1280,
    "camera_height": 720,
    "keep_camera_warm_s": 0,
    # Auto uses voice when confident and lip alternatives when uncertain. Use silent
    # around other speakers; lip/audio correlation cannot identify whose voice it is.
    "input_mode": "auto",  # "auto", "voice" (mic only), or "silent" (camera only)
    "use_mic": True,
    # Live camera view with tracking lines while you dictate.
    "show_camera": True,
    # Where the camera view sits, in px from its spot centred above the capsule. Drag the view
    # to move it (saved here); double-click it to put it back.
    "camera_view_offset": [0, 0],
    # The capsule is liquid glass over what is really behind it. That needs the capsule left
    # out of screen capture, so it does not show in recordings or screen shares. Set false to
    # record it: a frosted tint instead.
    "pill_glass": True,
    # Light or dark: "system" follows Windows' light/dark setting, "backdrop" follows what is
    # behind the glass (glass only). pill_size scales the capsule (1 = the 7 Dec size),
    # pill_opacity < 1 lets the desktop show through. pill_eyes: the two eyes (Josh, 8 Dec).
    "pill_tone": "system",
    "pill_size": 0.88,
    "pill_opacity": 0.78,
    "pill_eyes": True,
    # When the capsule is on screen: "always", "dictating" (hidden until a take starts, gone
    # again after the paste) or "never". Changes apply within 2 s, no restart (home window).
    "show_pill": "always",
    # Ask about your work (sd/ask.py): folders of .md notes to search (empty = off), whose notes
    # they are, the model and how long to wait. ask_hotkey opens the ask box even while the
    # capsule is hidden. Only the few excerpts that answer a question are sent to Claude.
    "ask_folders": [],
    "ask_owner": "",
    "ask_model": "",
    "ask_timeout_s": 25,
    "ask_hotkey": ["ctrl", "alt", "q"],
    # Run this command after each paste with {"text": ..., "at": ...} on stdin, for example to
    # keep a log in another app. A list, like ["node", "my-logger.mjs"]. Empty: off.
    "send_command": [],
    # Show "Face the camera" when the head is turned more than this (0.25 is about 20 degrees).
    "turn_warn": 0.25,
    # Clips shorter than min_seconds are not read. A take that stays on the camera (mouthed,
    # or too quiet to hear) stops at max_seconds: its video is held in memory. A take where
    # the mic hears you talking turns the camera off and runs to max_voice_seconds (it used
    # to stop at 20 s too, mid-sentence: Josh, 8 Dec).
    "min_seconds": 0.8,
    "max_seconds": 20,
    "max_voice_seconds": 300,
    # Talking or mouthing: the mic starts on the key press. Once it hears at least
    # voice_confirm_s of sound above voice_rms (within 0.8 s) the take is a voice take: the
    # camera turns off and lips are never read, like Wispr Flow. If it never hears you, the
    # camera keeps watching and lips are read. The camera view only appears after
    # camera_view_after_s without talking, so it does not flash up when you speak.
    "voice_rms": 0.004,
    "voice_confirm_s": 0.3,
    "camera_view_after_s": 0.8,
    # Long voice takes are transcribed in pieces while you talk: at a pause after
    # stream_min_s, or at the softest point by stream_max_s. Letting go then only waits for
    # the last few seconds.
    "stream_min_s": 8,
    "stream_max_s": 24,
    # Lip-reading model.
    "model_config": "configs/LRS3_V_WER19.1.ini",
    "beam_size": 10,
    "int8": False,  # 8-bit weights: faster on the CPU
    "use_lm": True,  # the separate English language model used while decoding
    "nbest": 5,
    "threads": 8,
    # Takes at least this long are decoded by CTC candidates + one rescoring pass instead of
    # the step-by-step beam search: about the same accuracy from 4 s up, 4 to 7x faster.
    # Shorter takes keep the beam search, which is more accurate on them. 0 = always beam.
    # 4 s chosen by Josh on 4 Dec (at 4.6 s: 35.1% vs 34.3% words wrong, 1.0 s vs 4.2 s).
    "fast_decode_after_s": 4,
    # Score bonus per word piece when ranking the beam's guesses. The model prefers guesses
    # that drop sentence endings; 0.5 took held-out short takes from 31.5% to 29.0% wrong
    # (0.25 to 1.0 all helped; 2.0 hurt). 0 = the model's own ranking.
    "length_bonus": 0.5,
    # Clean-up: "auto" = Claude Haiku if a key is saved (home window, Connect Claude), else
    # Ollama if it is running, else "basic". Or force "claude", "ollama", "basic" or "none".
    "cleanup": "auto",
    "claude_model": "claude-haiku-5-5",
    "claude_effort": "low",
    "claude_timeout_s": 8,
    # After a cold start the Claude library loads in the background (up to a minute). A take
    # made before it is ready waits this long, then uses the local clean-up instead.
    "claude_load_wait_s": 10,
    "ollama_url": "http://127.0.0.1:11434",
    "ollama_model": "qwen3:4b",
    "ollama_timeout_s": 20,
    # Keep the LLM loaded this long after each use (it is unloaded when dictation turns off).
    "ollama_keep_alive": "4h",
    # Names and terms the clean-up should prefer when a guess looks like them.
    "words": [],
    # "paste" (clipboard + Ctrl+V, restores the clipboard) or "type" (key by key).
    "paste_mode": "paste",
    "restore_clipboard": True,
    # Keep a local history of what the model read (text only, never video).
    "save_history": True,
}


def save_key(key, value):
    """Set one setting in config.json, keeping everything else in it."""
    path = os.path.join(ROOT, "config.json")
    cfg = {}
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    cfg[key] = value
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp, path)


def load():
    cfg = dict(DEFAULTS)
    path = os.path.join(ROOT, "config.json")
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            cfg.update(json.load(f))
    return cfg
