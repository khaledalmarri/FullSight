# Windows counterpart of scripts/dev.sh: the Python backend and the Next.js frontend.
#
#   .\scripts\dev.ps1                      backend on :8000, frontend on :3000
#   .\scripts\dev.ps1 -BackendPort 8010
param([int]$BackendPort = 8000, [int]$FrontendPort = 3000)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

if (Get-NetTCPConnection -LocalPort $BackendPort -State Listen -ErrorAction SilentlyContinue) {
    Write-Error "Port $BackendPort is already in use. Pass -BackendPort to choose another."
}

# The browser calls the API directly, so the frontend needs to know where it is.
"NEXT_PUBLIC_API_BASE=http://127.0.0.1:$BackendPort" | Out-File -Encoding ascii frontend\.env.local

Write-Host "-> backend  http://127.0.0.1:$BackendPort"
$backend = Start-Process -PassThru -NoNewWindow .venv\Scripts\python.exe -ArgumentList "-m", "full_sight", "--port", $BackendPort
Write-Host "-> frontend http://localhost:$FrontendPort"
$frontend = Start-Process -PassThru -NoNewWindow npm.cmd -ArgumentList "run", "dev", "--", "--port", $FrontendPort -WorkingDirectory frontend
try {
    Wait-Process -Id $backend.Id, $frontend.Id
} finally {
    foreach ($p in $backend, $frontend) { if (-not $p.HasExited) { taskkill /PID $p.Id /T /F | Out-Null } }
}
