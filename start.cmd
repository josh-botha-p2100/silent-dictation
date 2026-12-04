@echo off
rem Silent Dictation: hold Ctrl+Alt and mouth words, let go to paste. Ctrl+C here quits.
cd /d "%~dp0"
set PYTHONUTF8=1
title Silent Dictation
".venv\Scripts\python.exe" dictate.py
pause
