@echo off
setlocal
chcp 65001 >nul

set "SCRIPT_DIR=%~dp0"
set "PYTHON_EXE=%SCRIPT_DIR%..\runtime\python.exe"

if exist "%PYTHON_EXE%" (
    "%PYTHON_EXE%" "%SCRIPT_DIR%download_models.py"
) else (
    python "%SCRIPT_DIR%download_models.py"
)

if errorlevel 1 (
    echo 模型下载失败，请检查网络或镜像配置后重试。
    exit /b 1
)

echo 模型下载完成。
