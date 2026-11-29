@echo off
rem Whole task in one command: preflight -> smoke test -> speed bench -> training -> calibration and inference -> id_model_result.zip
rem Re-running this file resumes where it stopped (finished stages are skipped; training continues from run\train\last.pt).
rem Optional settings (set in the same terminal before running):
rem   set HOURS=14         training time cap in hours (default 14)
rem   set EPOCHS=100       training epoch cap (default 100); whichever of HOURS and EPOCHS is reached first ends training
rem   set BATCH=256        training batch (halved automatically if GPU memory is short)
rem   set LAYERS=8  set DMODEL=512  set HEADS=8   model size (6 to 8 layers, d 384 to 512 suggested)
rem   set LR=5e-4          peak learning rate
rem   set EVAL_MIN=60      minutes between hold-out evaluations after the first hour
rem   set INFER_SHARD=8192 games per inference shard
rem   set DEVICE=cuda      (use CUDA_VISIBLE_DEVICES to choose a GPU; do not write cuda:1)
rem   set MIN_GPU_GB=12    minimum free GPU memory required by the preflight
rem   set SKIP_SMOKE=1     skip the smoke test (only after it passed once)
rem   set SMOKE_ONLY=1     stop after the smoke test
rem To stop gracefully: create an empty file run\STOP (training saves and exits). Delete it before running again.
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "ID_BUNDLE=%~dp0"
set PYTHONIOENCODING=utf-8
if not defined PY set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [ERROR] Python not found: %PY%
  echo         Run setup_env.bat first, or set PY to the python.exe of an existing environment that has CUDA torch.
  exit /b 1
)
"%PY%" code\id_run.py %*
