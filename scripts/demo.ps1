<#
.SYNOPSIS
Runs the whole Harbour demo as one process.

.DESCRIPTION
Builds the front end if frontend\dist is missing, then serves the app and the API together at
http://127.0.0.1:8000/. Needs the Python environment in .venv (see requirements.txt) and Node.js with npm.

.EXAMPLE
.\scripts\demo.ps1
#>
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

if (-not (Test-Path "frontend\dist\index.html")) {
    Write-Host "frontend\dist is missing, so the front end is being built first."
    Push-Location frontend
    try {
        if (-not (Test-Path "node_modules")) {
            npm ci
            if ($LASTEXITCODE -ne 0) { throw "npm ci failed" }
        }
        npm run build
        if ($LASTEXITCODE -ne 0) { throw "npm run build failed" }
    }
    finally {
        Pop-Location
    }
}

if (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue) {
    Write-Error "Port 8000 is already in use. Stop the other process and run this again."
}

Write-Host "Harbour is starting at http://127.0.0.1:8000/"
Write-Host "The first portfolio request waits for the models to fit, about 15 seconds. Press Ctrl+C to stop."
& $python -m robo.api
