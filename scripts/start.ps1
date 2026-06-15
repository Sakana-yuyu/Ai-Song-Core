# start.ps1 — launch the FastAPI backend and the Vite frontend in parallel.
# Run scripts\bootstrap.ps1 first.

$ErrorActionPreference = 'Stop'

$Root        = Split-Path -Parent $PSScriptRoot
$VenvPy      = Join-Path $Root '.venv\Scripts\python.exe'
$BackendDir  = Join-Path $Root 'backend'
$FrontendDir = Join-Path $Root 'frontend'

if (-not (Test-Path $VenvPy)) {
    Write-Error ".venv not found. Run scripts\bootstrap.ps1 first."
}

Write-Host "==> Starting backend (http://localhost:8000)" -ForegroundColor Cyan
& $VenvPy (Join-Path $Root 'scripts\asc.py') backend --host 127.0.0.1 --port 8000 --detach --wait-ready --startup-timeout 90
if ($LASTEXITCODE -ne 0) {
    throw "backend 启动失败，或 8000 端口已被不可复用的进程占用。"
}

Write-Host "==> Starting frontend (http://localhost:3000)" -ForegroundColor Cyan
$frontend = $null
if (Test-Path (Join-Path $FrontendDir 'node_modules')) {
    $frontend = Start-Process -FilePath 'npm' -ArgumentList 'run','dev' `
        -WorkingDirectory $FrontendDir -PassThru -NoNewWindow
} else {
    Write-Warning "frontend\node_modules missing — run npm install (or scripts\bootstrap.ps1)."
}

try {
    if ($frontend) {
        Wait-Process -Id $frontend.Id
    } else {
        Write-Host "前端未启动，按 Ctrl+C 结束。" -ForegroundColor Yellow
        while ($true) { Start-Sleep -Seconds 60 }
    }
} finally {
    if ($frontend -and -not $frontend.HasExited) {
        Stop-Process -Id $frontend.Id -Force -ErrorAction SilentlyContinue
    }
}
