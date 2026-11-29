@echo off
rem Pack whatever is finished into id_model_result.zip (safe to run while run_server.bat is still running; includes train logs, hold-out evaluations and checkpoints so far).
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "ID_BUNDLE=%~dp0"
set PYTHONIOENCODING=utf-8
if not defined PY set "PY=%~dp0venv\Scripts\python.exe"
"%PY%" code\id_run.py --pack-only
