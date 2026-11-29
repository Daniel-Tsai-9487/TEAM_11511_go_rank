@echo off
rem Print the current progress (stages, speed, training log tail, hold-out evaluations, inference shards).
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "ID_BUNDLE=%~dp0"
set PYTHONIOENCODING=utf-8
if not defined PY set "PY=%~dp0venv\Scripts\python.exe"
"%PY%" code\id_run.py --status
