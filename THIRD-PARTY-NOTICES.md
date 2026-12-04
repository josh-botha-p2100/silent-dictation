# Third-party notices

## Chaplin (base of this project)

github.com/amanvirparhar/chaplin, MIT, Copyright (c) 2025 Amanvir Parhar. This folder started as a
clone of it (see `LICENSE`); the lip-reading pipeline under `pipelines/` and `espnet/` comes from it.

## Auto-AVSR / Visual Speech Recognition for Multiple Languages

Imperial College London (Pingchuan Ma and others), Apache 2.0. The model code in `pipelines/` and
`espnet/`, the LRS3 visual model weights (downloaded by `setup.sh`, never committed) and
`pipelines/tokens/unigram5000.model` (from github.com/mpc001/auto_avsr).

## OpenWhispr

The transcript clean-up prompt in `sd/textclean.py` (`CLEANUP_PROMPT`, `DICTIONARY_SUFFIX`, `wrap`)
is OpenWhispr's, from github.com/OpenWhispr/openwhispr `src/locales/en/prompts.json`
("cleanupPrompt", "dictionarySuffix") and `src/config/prompts/index.ts` (`wrapCleanupTranscript`)
at commit 58ab984. Changed: em dashes replaced with colons, `{{agentName}}` set to "Silent Dictation".

```
MIT License

Copyright (c) 2024 OpenWhispr Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Faster-Whisper and Whisper small.en

SYSTRAN/faster-whisper (MIT) and OpenAI Whisper small.en weights in CTranslate2 format (MIT),
downloaded to `models/` (gitignored).
