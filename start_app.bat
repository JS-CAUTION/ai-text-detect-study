@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo   AI 检测、去 AI 味诊断与教师端多模态研判平台 - 一键启动
echo ============================================================
echo.

if not exist ".venv\Scripts\streamlit.exe" (
    echo [错误] 未找到虚拟环境 .venv\Scripts\streamlit.exe，请先安装依赖。
    pause
    exit /b 1
)

echo [1/2] 正在检查本地 Ollama (127.0.0.1:11435)...
powershell -NoProfile -Command "try { Invoke-RestMethod -Uri 'http://127.0.0.1:11435/api/tags' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if %errorlevel% neq 0 (
    where ollama >nul 2>nul
    if %errorlevel% equ 0 (
        echo [提示] 正在后台最小化启动本地 Ollama 服务 ^(E:\OllamaModels^)...
        start "Ollama Local Server (11435)" /min cmd /c "set OLLAMA_MODELS=E:\OllamaModels&& set OLLAMA_HOST=127.0.0.1:11435&& ollama serve"
        timeout /t 3 /nobreak >nul
    ) else (
        echo [警告] 未检测到 ollama 命令，将仅以离线规则与本地开源检测模式运行。
    )
) else (
    echo [OK] 本地 Ollama 服务已在运行中。
)

echo.
echo [2/2] 正在启动 Streamlit Web 平台 (默认地址: http://localhost:8501)...
echo       关闭此窗口即可停止 Web 服务。
echo.
".venv\Scripts\streamlit.exe" run app.py

echo.
echo [提示] 服务已退出。
pause
