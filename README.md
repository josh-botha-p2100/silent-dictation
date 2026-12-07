<div align="center">

# Silent Dictation

**Dictation for Windows that listens and reads your lips.**<br>
Speak and it types, like Wispr Flow. In a loud room it reads your lips as well.<br>
When you can't make a sound, just mouth the words.

<img src="docs/capsule.gif" alt="The dictation capsule: live input bars while you mouth, Thinking, then the text it pasted" width="560">

</div>

## Why

Voice dictation is fast until the room is loud, or you are on a call, or someone is asleep next
to you. Silent Dictation keeps a webcam on your lips while it listens, so it can tell your words
from the noise around you, and it still works when you only mouth them.

## What it does

- **One key.** Hold <kbd>Ctrl</kbd>+<kbd>Alt</kbd>, talk or mouth, let go: the text is pasted at
  your cursor in any app. Double-tap to lock it on, double-tap again to finish. <kbd>Esc</kbd>
  cancels.
- **Picks the right mode for the room.**

  | Situation | What it uses | Typical wait |
  |---|---|---|
  | Quiet room, you speak | Your voice (Whisper small.en, on your PC) | about 3 s |
  | Noisy room, you speak | Voice and lips combined | about 8 s |
  | You only mouth, no sound | Lips only (Auto-AVSR visual model, on your PC) | 5 to 10 s |

- **Knows it's your voice.** It checks that the sound rises and falls with your lips. Speech that
  doesn't move with your mouth (someone else talking) is ignored.
- **Clean text, not a transcript.** OpenWhispr's clean-up rules: fillers go, self-corrections are
  applied ("send it Thursday, no wait, Friday" becomes "Send it Friday."), spoken punctuation
  works, and your own names and terms are spelled right.
- **Learns your lips.** A short recording session (with some takes at the angle you really sit at)
  and a fine-tune on the CPU. On held-out sentences it took the lip model from 54% of words wrong
  to 33%, and from 55% to 30% with the head turned.
- **Learns from real use.** After a lip-read take, <kbd>Ctrl</kbd>+<kbd>Alt</kbd>+<kbd>F</kbd> opens
  a small box with what it typed. Change it to what you said and press <kbd>Enter</kbd>: the
  take's mouth crops and your text are kept locally (`training/fixes.jsonl`) for the next
  fine-tune, which then reports real dictation apart from the scripted sentences and won't switch
  to a model that is worse on it. Set `"fix_hotkey"` in `config.json` to change the keys, or `[]`
  to turn it off.
- **Stays out of the way.** A small liquid-glass capsule at the bottom of whichever screen you
  are working on, a live camera view while you dictate, and nothing else the rest of the time.
  Hover it to start a take with a click, cancel or stop one, or open your recent dictations
  (click one to paste it again, or copy it). The glass blurs what is really behind it, which
  means the capsule is left out of screen recordings and shares; set `"pill_glass": false` to
  record it.

<div align="center">
<img src="docs/states.png" alt="Capsule states: idle, starting, reading lips, hearing you, thinking, pasted text, face the camera, too short" width="900">
</div>

## How it works

```mermaid
flowchart LR
    K[Ctrl+Alt] --> C[Camera 720p<br>face mesh]
    K --> M[Microphone]
    C --> S{Sound moves<br>with your lips?}
    M --> S
    S -- no sound --> L[Lip reading]
    S -- someone else --> L
    S -- your voice, quiet --> W[Whisper]
    S -- your voice, noisy --> F[Whisper + lips]
    L --> T[Clean-up<br>Claude Haiku or local]
    W --> T
    F --> T
    T --> P[Paste at cursor]
```

Video and audio stay in memory on your PC and are never saved. With Claude connected, only the
text goes out. Training recordings (small grey crops of the mouth) stay on your PC and out of git.

## Home window

<img src="docs/home.png" alt="Home window: dictation on and off, Connect Claude, record sentences, teach it your lips" width="310" align="right">

The desktop icon opens a small home window:

- turn dictation on and off
- connect Claude for the smartest clean-up (the key goes into Windows Credential Manager)
- record training sentences, with a live view of the tracking and the exact mouth patch the
  model reads
- teach the model your lips, with progress, and see the before and after score

It only switches to your trained model when a test on sentences it never saw shows it reads you
better, including with your head turned.

<br clear="right">

## Set up (Windows)

1. Python 3.12 and [uv](https://github.com/astral-sh/uv), then:
   ```powershell
   uv venv --python 3.12 .venv
   uv pip install --python .venv\Scripts\python.exe torch torchvision torchaudio "mediapipe==0.10.21" opencv-python scipy scikit-image av six hydra-core pydantic pynput sentencepiece anthropic keyring faster-whisper sounddevice pillow
   ```
2. Models. Run `setup.sh` from Git Bash for the lip-reading model and its language model, then
   Whisper:
   ```powershell
   .venv\Scripts\python.exe -c "from faster_whisper import download_model; download_model('small.en', output_dir='models/whisper-small.en')"
   ```
3. Desktop icon (optional):
   ```powershell
   powershell -File tools\make-shortcut.ps1
   ```
4. Open it, press **Turn on**, and press **Connect Claude** if you have an Anthropic API key.

Your own settings go in `config.json` (not committed): custom words, hotkey, camera, modes. See
`sd/config.py` for everything you can set.

## Under the hood

| Path | What |
|---|---|
| `dictate.py` | The app: hotkey, camera, mic, choosing the mode, paste |
| `hub.py` | Home window |
| `sd/engine.py`, `sd/fastdecode.py` | Lip reading: resampling to 25 fps, mouth crops, top-5 guesses, fast decoding |
| `sd/voice.py` | Whisper, noise analysis, the lip and sound sync check |
| `sd/cleanup.py`, `sd/claude.py`, `sd/textclean.py` | Clean-up with Claude Haiku, a local LLM or rules |
| `sd/pill.py` | The capsule and its recent list: per-pixel-alpha layered windows drawn with PIL |
| `sd/glass.py` | Liquid glass: backdrop capture, blur, rim lens and light, monitor and DPI lookup |
| `sd/preview.py`, `sd/tracking.py` | Live camera view and face-mesh drawing |
| `train_record.py`, `train_finetune.py` | Training session and fine-tune |
| `sd/fixlast.py` | <kbd>Ctrl</kbd>+<kbd>Alt</kbd>+<kbd>F</kbd>: correct the last take and keep it as training data |
| `tools/` | Benchmarks, checks, the capsule demo and the README media |
| `pipelines/`, `espnet/` | The Auto-AVSR model code, via Chaplin |

Changes to the lip-reading pipeline from Chaplin: frames are resampled to the 25 fps the model was
trained on (Chaplin fed it 16 fps), 720p frames are kept in memory instead of a low-resolution
video file, the top five guesses go to the clean-up instead of one, and a Windows encoding bug
is fixed.

## Credits

Built on [Chaplin](https://github.com/amanvirparhar/chaplin) by Amanvir Parhar (MIT). Lip-reading
models from [Auto-AVSR](https://github.com/mpc001/auto_avsr), Imperial College London (Apache 2.0).
Clean-up prompt from [OpenWhispr](https://github.com/OpenWhispr/openwhispr) (MIT). Speech
recognition by [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and OpenAI Whisper
(MIT). Details in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
