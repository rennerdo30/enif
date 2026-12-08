#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Build and launch Enif (desktop GUI by default, or CLI when passing `cli ...`).
.EXAMPLE
    .\scripts\run.ps1
    .\scripts\run.ps1 -Release
    .\scripts\run.ps1 cli serve
    .\scripts\run.ps1 -Release cli hw
#>
param(
    [switch]$Release,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

$ErrorActionPreference = "Stop"
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $cargoArgs = @("run")
    if ($Release) {
        $cargoArgs += "--release"
    }

    if ($Rest.Count -gt 0 -and $Rest[0].ToLowerInvariant() -eq "cli") {
        $cargoArgs += @("--package", "enif-cli", "--")
        if ($Rest.Count -gt 1) {
            $cargoArgs += $Rest[1..($Rest.Count - 1)]
        }
    } else {
        $cargoArgs += @("--package", "enif-gui")
    }

    & cargo @cargoArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
