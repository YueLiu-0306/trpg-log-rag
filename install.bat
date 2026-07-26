@echo off
chcp 65001 >nul
title TRPG Log RAG Installer

echo.
echo  ================================================
echo    TRPG Log RAG - 一键安装
echo  ================================================
echo.

REM Try to find Python 3.10+
set PYTHON=

REM Check conda trpg-rag environment first
if exist "D:\LiuYue\anaconda\envs\trpg-rag\python.exe" (
    set PYTHON=D:\LiuYue\anaconda\envs\trpg-rag\python.exe
    echo  [√] 使用 conda 环境: trpg-rag
) else (
    REM Try system python
    python --version 2>nul
    if not errorlevel 1 (
        for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYVER=%%i
        echo  Python version: %PYVER%
        set PYTHON=python
    )
)

if "%PYTHON%"=="" (
    echo.
    echo  [×] 未找到 Python 3.10+，请先安装：
    echo      conda create -n trpg-rag python=3.10 -y
    echo      conda activate trpg-rag
    echo.
    pause
    exit /b 1
)

echo  Python: %PYTHON%
echo.

REM Install dependencies
echo  [1/3] 安装 Python 依赖...
"%PYTHON%" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo.
    echo  [×] 依赖安装失败，请检查网络或手动安装
    pause
    exit /b 1
)
echo  [√] 依赖安装完成
echo.

REM Check .env
echo  [2/3] 检查配置文件...
if not exist ".env" (
    copy .env.example .env >nul
    echo  [!] 已从模板创建 .env 文件
    echo  [!] 请编辑 .env 填入 LLM_API_KEY (DeepSeek 或其他 OpenAI 兼容 API)
    echo  [!] 不填也可以使用，仅检索功能 (不生成 AI 回答)
) else (
    echo  [√] .env 已存在
)
echo.

REM Set HF mirror
set HF_ENDPOINT=https://hf-mirror.com
echo  [3/3] 设置 HuggingFace 镜像: https://hf-mirror.com
echo.

echo  ================================================
echo    安装完成！
echo  ================================================
echo.
echo  启动方式：
echo    run.bat
echo.
echo  然后浏览器访问 http://localhost:8000
echo.
pause
