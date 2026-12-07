"""Transcribe a recording (a meeting, a voice note) with the same voice model dictation uses.

    .venv\\Scripts\\python.exe tools\\transcribe.py <audio file> [--threads N] [--beam N]

Prints one JSON object on stdout:
    {"text": "...", "segments": [{"start": 0.0, "end": 4.2, "text": "..."}], "seconds": 600.0,
     "took_s": 95.1}
On failure: exit code 1 and one line on stderr starting "transcribe: ".

Loads its own copy of the model (about 0.5 GB of RAM while it runs), so it can run while
dictation is on. It runs at below-normal priority on 4 threads by default so dictation stays
quick. WAV is read directly (any rate or channels); other formats need a working ffmpeg decoder.
Names and terms in config.json "words" are given to the model as hints.
"""
import argparse
import ctypes
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

BELOW_NORMAL = 0x00004000


def fail(msg):
    sys.stderr.write(f"transcribe: {msg}\n")
    sys.exit(1)


def read_audio(path):
    """16 kHz mono float32. WAV is read directly (8, 16, 24 or 32-bit PCM, any rate or channel
    count); other formats go through faster-whisper's decoder."""
    import wave

    import numpy as np

    if not path.lower().endswith(".wav"):
        from faster_whisper.audio import decode_audio
        return decode_audio(path, sampling_rate=16000)
    with wave.open(path, "rb") as w:
        ch, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width == 1:
        a = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif width == 2:
        a = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        a = ((b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)) << 8 >> 8).astype(np.float32) / 8388608
    elif width == 4:
        a = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648
    else:
        raise ValueError(f"unsupported WAV sample width {width}")
    a = a.reshape(-1, ch).mean(axis=1) if ch > 1 else a
    if rate != 16000:
        m = int(round(a.size * 16000 / rate))
        a = np.interp(np.linspace(0, a.size - 1, m), np.arange(a.size), a).astype(np.float32)
    return np.ascontiguousarray(a, dtype=np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Transcribe a recording to JSON.")
    ap.add_argument("path")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--beam", type=int, default=5, help="beam size; 1 is faster, 5 more accurate")
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if not os.path.isfile(a.path):
        fail(f"no such file: {a.path}")
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), BELOW_NORMAL)
    except Exception:
        pass
    t0 = time.perf_counter()
    try:
        from faster_whisper import WhisperModel


        from sd.config import load
        from sd.voice import Whisper, word_prompt

        model_dir = Whisper().model_dir
        if not os.path.isfile(os.path.join(model_dir, "model.bin")):
            fail(f"voice model missing: {model_dir}")
        audio = read_audio(a.path)
        if audio.size == 0:
            fail("the file has no audio")
        model = WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=max(1, a.threads))
        segments, info = model.transcribe(
            audio, language="en", beam_size=max(1, a.beam), temperature=0.0,
            condition_on_previous_text=False, vad_filter=True,
            vad_parameters={"threshold": 0.35, "min_silence_duration_ms": 500, "speech_pad_ms": 250},
            initial_prompt=word_prompt(load().get("words", [])) or None,
        )
        out = []
        for s in segments:
            text = s.text.strip()
            if text:
                out.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": text})
    except SystemExit:
        raise
    except Exception as e:
        fail(f"{type(e).__name__}: {e}".replace("\n", " "))
    print(json.dumps({"text": " ".join(s["text"] for s in out), "segments": out,
                      "seconds": round(audio.size / 16000, 2), "took_s": round(time.perf_counter() - t0, 1)}))


if __name__ == "__main__":
    main()
