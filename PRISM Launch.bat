@echo off
cd /d "%~dp0"
title PRISM — Scam Detection System
color 0A

echo.
echo  ██████╗ ██████╗ ██╗███████╗███╗   ███╗
echo  ██╔══██╗██╔══██╗██║██╔════╝████╗ ████║
echo  ██████╔╝██████╔╝██║███████╗██╔████╔██║
echo  ██╔═══╝ ██╔══██╗██║╚════██║██║╚██╔╝██║
echo  ██║     ██║  ██║██║███████║██║ ╚═╝ ██║
echo  ╚═╝     ╚═╝  ╚═╝╚═╝╚══════╝╚═╝     ╚═╝
echo.
echo  Advanced Scam Detection System
echo  ─────────────────────────────────────────
echo.

:: ── Find Python ──────────────────────────────
set PY_CMD=
where py >nul 2>nul && set PY_CMD=py
if "%PY_CMD%"=="" (
    where python >nul 2>nul && set PY_CMD=python
)
if "%PY_CMD%"=="" (
    echo  [ERROR] Python not found. Please install Python 3.8+
    echo  https://www.python.org/downloads/
    pause
    exit /b 1
)

:: ── Check dependencies installed ─────────────
%PY_CMD% -c "import flask" >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo  [SETUP] Installing dependencies, please wait...
    %PY_CMD% -m pip install -r requirements.txt --quiet
    echo  [SETUP] Done!
    echo.
)

:: ── Start server ─────────────────────────────
echo  PRISM is starting at http://localhost:5000
echo  ─────────────────────────────────────────
echo   PRESS CTRL+C TO STOP THE SERVER
echo  ─────────────────────────────────────────
echo.
%PY_CMD% app.py
