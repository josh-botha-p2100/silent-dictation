@echo off
rem Training session: mouth the sentences shown, Space to record. Saves mouth crops locally.
cd /d "%~dp0"
set PYTHONUTF8=1
".venv\Scripts\python.exe" train_record.py
