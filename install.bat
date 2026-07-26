@echo off
title TRPG Log RAG Installer

echo.
echo  ================================================
echo    TRPG Log RAG - One Click Installer
echo  ================================================
echo.

REM Try to find Python 3.10+
set PYTHON=

REM Check conda trpg-rag environment first
if exist "D:\LiuYue\anaconda\envs\trpg-rag\python.exe" (
    set PYTHON=D:\LiuYue\anaconda\envs\trpg-rag\python.exe
    echo  [OK] Using conda env: trpg-rag
) else (
    REM Try system python
    python --version 2>nul
    if not errorlevel 1 (
        set PYTHON=python
        for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYVER=%%i
        echo  Python version: %PYVER%
    )
)

if "%PYTHON%"=="" (
    echo.
    echo  [ERROR] Python 3.10+ not found!
    echo  Please install it first:
    echo      conda create -n trpg-rag python=3.10 -y
    echo.
    pause
    exit /b 1
)

echo  Python: %PYTHON%
echo.

REM Install dependencies
echo  [1/3] Installing Python packages...
"%PYTHON%" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo.
    echo  [ERROR] Install failed. Check network or try manual install.
    pause
    exit /b 1
)
echo  [OK] Dependencies installed
echo.

REM Check .env
echo  [2/3] Checking config...
if not exist ".env" (
    copy .env.example .env >nul
    echo  [!] Created .env from template
    echo  [!] Edit .env to add your LLM_API_KEY (DeepSeek or other OpenAI-compatible API)
    echo  [!] You can still use the app without it (retrieval only, no AI answers)
) else (
    echo  [OK] .env exists
)
echo.

REM Set HF mirror
set HF_ENDPOINT=https://hf-mirror.com
echo  [3/3] HuggingFace mirror: https://hf-mirror.com
echo.

echo  ================================================
echo    Install complete!
echo  ================================================
echo.
echo  To start:  run.bat
echo  Then open: http://localhost:8000
echo.
pause
