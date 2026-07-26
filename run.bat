@echo off
chcp 65001 >nul
title TRPG Log RAG

echo.
echo  ================================================
echo    TRPG Log RAG - 启动中...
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
    echo  [×] 未找到 Python，请先运行 install.bat
    pause
    exit /b 1
)

REM Set HF mirror for model downloads
set HF_ENDPOINT=https://hf-mirror.com

echo  Python: %PYTHON%
echo  HuggingFace 镜像: https://hf-mirror.com
echo.
echo  浏览器将自动打开 http://localhost:8000
echo  按 Ctrl+C 停止服务
echo.

"%PYTHON%" app.py

pause
