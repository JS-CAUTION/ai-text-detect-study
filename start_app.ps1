$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  AI 检测、去 AI 味诊断与教师端多模态研判平台 - 一键启动" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

try {
    $stExe = Join-Path $PSScriptRoot ".venv\Scripts\streamlit.exe"
    if (-not (Test-Path $stExe)) {
        throw "未找到虚拟环境: $stExe，请先运行 pip install -r requirements.txt。"
    }

    Write-Host "[1/2] 正在检查本地 Ollama 服务 (127.0.0.1:11435)..."
    $ollamaUp = $false
    try {
        Invoke-RestMethod -Uri "http://127.0.0.1:11435/api/tags" -TimeoutSec 2 | Out-Null
        $ollamaUp = $true
    } catch {
        $ollamaUp = $false
    }

    if (-not $ollamaUp) {
        $ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
        if ($ollamaCmd) {
            Write-Host "[提示] 正在后台最小化启动本地 Ollama 服务 (E:\OllamaModels)..." -ForegroundColor Yellow
            $env:OLLAMA_MODELS = "E:\OllamaModels"
            $env:OLLAMA_HOST = "127.0.0.1:11435"
            Start-Process -FilePath $ollamaCmd.Source -ArgumentList "serve" -WindowStyle Minimized
            Start-Sleep -Seconds 3
        } else {
            Write-Host "[警告] 未检测到 ollama 命令，将以离线规则与本地开源检测模式运行。" -ForegroundColor Yellow
        }
    } else {
        Write-Host "[OK] 本地 Ollama 服务已在运行中。" -ForegroundColor Green
    }

    Write-Host ""
    Write-Host "[2/2] 正在启动 Streamlit Web 平台 (默认地址: http://localhost:8501)..." -ForegroundColor Green
    Write-Host "      关闭此窗口即可停止 Web 服务。"
    Write-Host ""

    & $stExe run app.py
} catch {
    Write-Host "`n[错误] 启动失败: $($_.Exception.Message)" -ForegroundColor Red
} finally {
    Write-Host ""
    Read-Host "服务已退出，按回车键关闭窗口"
}
