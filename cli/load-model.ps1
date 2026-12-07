param(
    [Parameter(Mandatory=$true, Position=0)]
    [string]$ModelPath,

    [Parameter(Mandatory=$false)]
    [string]$ServerUrl = ""
)

if (-not (Test-Path -LiteralPath $ModelPath)) {
    Write-Error "Model file not found: $ModelPath"
    exit 1
}

if ([string]::IsNullOrWhiteSpace($ServerUrl)) {
    $UrlFile = Join-Path (Split-Path -Parent $PSScriptRoot) ".chromatic-url"
    if (Test-Path -LiteralPath $UrlFile) {
        $ServerUrl = (Get-Content -LiteralPath $UrlFile -Raw).Trim()
    } else {
        $ServerUrl = "http://localhost:3456"
    }
}

$FileName = [System.IO.Path]::GetFileName($ModelPath)
$EncodedName = [System.Uri]::EscapeDataString($FileName)
$Endpoint = "$ServerUrl/api/models/import?filename=$EncodedName"

Write-Host "Uploading '$FileName' to $ServerUrl ..." -ForegroundColor Cyan

try {
    $Response = Invoke-RestMethod -Uri $Endpoint -Method Post -InFile $ModelPath -ContentType "application/octet-stream"
    $Arch = ($Response.architecture -join " -> ")
    Write-Host "Loaded model: $($Response.modelName) [$($Response.format)] ($Arch)" -ForegroundColor Green
    Write-Host "Active browser viewers notified: $($Response.connectedViewers)" -ForegroundColor Gray
} catch {
    Write-Error "Failed to load model: $_"
    exit 1
}
