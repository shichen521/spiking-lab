$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here
& python -m pytest tests -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "SPIKING_LAB_VERIFY: PASS"
