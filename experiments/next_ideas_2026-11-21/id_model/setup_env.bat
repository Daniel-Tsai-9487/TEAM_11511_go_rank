@echo off
rem Create a Python virtual environment inside this folder and install the packages the task needs.
rem Skip this if the server already has an environment from an earlier task bundle (torch with CUDA, numpy, pandas):
rem   set PY=<full path of that python.exe>   and then run run_server.bat directly.
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if exist venv\Scripts\python.exe goto :install
where py >nul 2>nul && ( py -3 -m venv venv ) || ( python -m venv venv )
if not exist venv\Scripts\python.exe (
  echo [ERROR] Could not create the virtual environment. Install Python 3.10 or newer first, then run this again.
  exit /b 1
)

:install
venv\Scripts\python.exe -m pip install --upgrade pip || exit /b 1
venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126 || exit /b 1
venv\Scripts\python.exe -m pip install numpy || exit /b 1
venv\Scripts\python.exe -c "import torch; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" || exit /b 1
echo [OK] Environment ready. Next: run_server.bat
