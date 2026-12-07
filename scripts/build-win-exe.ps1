$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
$DistWin = Join-Path $RootDir "dist-win"

Set-Location -LiteralPath $RootDir

if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Write-Host "Node.js 20+ is required to build ChromaticNeuralLab.exe" -ForegroundColor Red
    exit 1
}

Write-Host "Step 1: Creating standalone dist-win/ bundle..." -ForegroundColor Cyan
node scripts/bundle-server.mjs

Set-Location -LiteralPath $DistWin

Write-Host "Step 2: Generating Node.js Single Executable Application (SEA) blob..." -ForegroundColor Cyan
node --experimental-sea-config sea-config.json

$NodeExe = (Get-Command node).Source
$OutExe = Join-Path $DistWin "ChromaticNeuralLab.exe"
Copy-Item -LiteralPath $NodeExe -Destination $OutExe -Force

if (Get-Command signtool -ErrorAction SilentlyContinue) {
    try {
        signtool remove /s $OutExe | Out-Null
    } catch {
        Write-Host "Notice: Could not strip signature via signtool (continuing)." -ForegroundColor Yellow
    }
}

Write-Host "Step 3: Injecting server bundle into ChromaticNeuralLab.exe..." -ForegroundColor Cyan
npx --yes postject $OutExe NODE_SEA_BLOB sea-prep.blob --sentinel-fuse NODE_SEA_FUSE_fce680ab2cc467b6e072b8b5df1996b2

Write-Host ""
Write-Host "Success! Built standalone executable:" -ForegroundColor Green
Write-Host "  $OutExe" -ForegroundColor White
Write-Host "Keep ChromaticNeuralLab.exe alongside the dist\ and cli\ folders in dist-win\." -ForegroundColor Gray
Write-Host "Launch with: .\ChromaticNeuralLab.exe --prod --port 3456 --auto-port --open" -ForegroundColor Cyan
