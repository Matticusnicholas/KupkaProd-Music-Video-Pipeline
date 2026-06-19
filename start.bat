@echo off
setlocal enableextensions
cd /d "%~dp0"
title KupkaProd Music Video Pipeline
set "TOOLS=%~dp0tools"

echo ============================================================
echo  KupkaProd Music Video Pipeline - launcher
echo ============================================================

REM ---- 1. Locate uv (PATH first, then a local copy) ----------
set "UV="
where uv >nul 2>nul && set "UV=uv"
if not defined UV if exist "%TOOLS%\uv.exe" set "UV=%TOOLS%\uv.exe"

REM ---- 2. Download uv once if still missing (~30MB) ----------
if not defined UV (
  echo [setup] Installing uv ^(one-time download^)...
  if not exist "%TOOLS%" mkdir "%TOOLS%"
  powershell -ExecutionPolicy Bypass -NoProfile -Command "$env:UV_INSTALL_DIR='%TOOLS%'; irm https://astral.sh/uv/install.ps1 ^| iex"
  if exist "%TOOLS%\uv.exe" set "UV=%TOOLS%\uv.exe"
)
if not defined UV (
  echo [error] Could not install uv. Check your internet/proxy and run start.bat again.
  pause
  exit /b 1
)

REM ---- 3. Create the venv (uv fetches Python 3.11 itself) -----
if not exist ".venv\pyvenv.cfg" (
  echo [setup] Creating virtual environment with Python 3.11...
  "%UV%" venv --python 3.11
  if errorlevel 1 ( echo [error] Virtual environment creation failed. & pause & exit /b 1 )
)

REM ---- 4. Install dependencies once --------------------------
if not exist ".venv\.deps_ok" (
  echo [setup] Installing dependencies ^(first run only^)...
  "%UV%" pip install -r requirements.txt
  if errorlevel 1 ( echo [error] Dependency install failed. & pause & exit /b 1 )
  echo ok> ".venv\.deps_ok"
)

REM ---- 5. Environment doctor (non-fatal) --------------------
echo.
"%UV%" run python -m music_video_pipeline.doctor
echo.

REM ---- 6. Launch the GUI ------------------------------------
echo [run] Launching GUI...
"%UV%" run python -m music_video_pipeline --gui
if errorlevel 1 (
  echo.
  echo [error] The app exited with an error - see the messages above.
  pause
)
endlocal
