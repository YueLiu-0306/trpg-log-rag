@echo off
title TRPG Log RAG

echo.
echo  ================================================
echo    TRPG Log RAG - Starting...
echo  ================================================
echo.

REM Find Python
set PYTHON=

if exist "D:\LiuYue\anaconda\envs\trpg-rag\python.exe" (
    set PYTHON=D:\LiuYue\anaconda\envs\trpg-rag\python.exe
) else (
    python --version 2>nul
    if not errorlevel 1 (
        set PYTHON=python
    )
)

if "%PYTHON%"=="" (
    echo  [ERROR] Python not found. Run install.bat first.
    pause
    exit /b 1
)

REM Set env vars for UTF-8 and HF mirror
set HF_ENDPOINT=https://hf-mirror.com
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

echo  Python: %PYTHON%
echo  HF Mirror: https://hf-mirror.com
echo.
echo  Browser will open http://localhost:8000
echo  Press Ctrl+C to stop
echo.

"%PYTHON%" -X utf8 app.py

pause
