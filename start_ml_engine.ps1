# ──────────────────────────────────────────────
#  ClaimShield — ML Engine Startup Script
#  Run this BEFORE starting the Node.js server.
# ──────────────────────────────────────────────

$mlDir = Join-Path $PSScriptRoot "ml_engine"

Write-Host ""
Write-Host "  ╔═══════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "  ║   ClaimShield ML Engine — Startup         ║" -ForegroundColor Cyan
Write-Host "  ╚═══════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Starting FastAPI risk service on http://127.0.0.1:8000 ..." -ForegroundColor Yellow
Write-Host ""

Set-Location $mlDir
$env:CLAIMSHIELD_MODEL_DIR = "models/"
py -3.14 -m uvicorn claimshield.api:app --host 127.0.0.1 --port 8000 --log-level info
