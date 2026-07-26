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

REM Set HF mirror for model downloads
set HF_ENDPOINT=https://hf-mirror.com

echo  Python: %PYTHON%
echo  HF Mirror: https://hf-mirror.com
echo.
echo  Browser will open http://localhost:8000
echo  Press Ctrl+C to stop
echo.

"%PYTHON%" app.py

pause
