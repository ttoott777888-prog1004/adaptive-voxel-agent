$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

if (-not (Test-Path ".venv\Scripts\python.exe")) {
  Write-Host "[1/3] Creating venv..."
  py -3 -m venv .venv
}

Write-Host "[2/3] Installing dependencies..."
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "[3/3] Starting server..."
.\.venv\Scripts\python.exe .\run.py
