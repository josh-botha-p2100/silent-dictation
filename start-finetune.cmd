@echo off
rem Teach the model your lips from the training session recordings. Takes a while on the CPU.
cd /d "%~dp0"
set PYTHONUTF8=1
title Silent Dictation: fine-tune
".venv\Scripts\python.exe" train_finetune.py %*
pause
