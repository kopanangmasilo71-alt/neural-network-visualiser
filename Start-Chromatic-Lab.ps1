param(
    [switch]$Dev
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Write-Host "Node.js is not installed or not in PATH. Install Node.js LTS from https://nodejs.org/" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

if (-not $Dev -and (Test-Path -LiteralPath "dist-win\server.cjs") -and (Test-Path -LiteralPath "dist-win\dist\index.html")) {
    Write-Host "Starting Chromatic Neural Lab [Prebuilt Portable Fast-Start]..." -ForegroundColor Green
    node dist-win\server.cjs --prod --port 3456 --auto-port --open
    exit 0
}

if (-not (Test-Path -LiteralPath "node_modules\tsx")) {
    Write-Host "First-time setup: installing dependencies..." -ForegroundColor Cyan
    npm install --legacy-peer-deps
}

if ($Dev) {
    Write-Host "Starting Chromatic Neural Lab in Dev Mode..." -ForegroundColor Green
    npx tsx server.ts --port 3456 --auto-port --open
    exit 0
}

if (-not (Test-Path -LiteralPath "dist\index.html")) {
    Write-Host "First-time optimization: building fast production frontend bundle..." -ForegroundColor Cyan
    npm run build
}

Write-Host "Starting Chromatic Neural Lab [Fast Prebuilt Mode] on a dedicated free port (starting from 3456)..." -ForegroundColor Green
Write-Host "Your browser will open automatically. Keep this window open while using the app." -ForegroundColor Gray

npx tsx server.ts --prod --port 3456 --auto-port --open
