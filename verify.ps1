param(
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

function Test-Python {
    param(
        [string]$Command,
        [string[]]$Prefix = @()
    )
    $probeArgs = @($Prefix) + @("-c", "import numpy, pytest")
    try {
        & $Command @probeArgs 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    }
    catch {
        return $false
    }
}

if ($Python) {
    $candidates = @(
        @{ Command = $Python; Prefix = @() }
    )
}
else {
    $candidates = @(
        @{ Command = "python"; Prefix = @() },
        @{ Command = "py"; Prefix = @("-3") },
        @{ Command = "python3"; Prefix = @() }
    )
}

$chosen = $null
foreach ($candidate in $candidates) {
    if (Test-Python -Command $candidate.Command -Prefix $candidate.Prefix) {
        $chosen = $candidate
        break
    }
}

if ($null -eq $chosen) {
    Write-Host "SPIKING_LAB_VERIFY: FAIL (no Python with numpy and pytest found; pass -Python <executable>)"
    exit 1
}

$runArgs = @($chosen.Prefix) + @("-m", "pytest", "tests", "-o", "addopts=", "-q")
& $chosen.Command @runArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "SPIKING_LAB_VERIFY: PASS"
