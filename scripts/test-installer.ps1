# Installer lifecycle test. CI ONLY: installs Enif for the current user,
# writes HKCU and %LOCALAPPDATA%, and uninstalls again. Refuses to run
# outside GitHub Actions so it can never touch a real user profile.
#   scripts/test-installer.ps1 -Setup <enif-x.y.z-setup.exe> -Version <x.y.z>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Setup,
    [Parameter(Mandatory)][string]$Version
)
$ErrorActionPreference = 'Stop'
if ($env:GITHUB_ACTIONS -ne 'true') { throw 'test-installer.ps1 runs only on disposable CI runners.' }

$dir = Join-Path $env:LOCALAPPDATA 'Programs\enif'
$guiExe = Join-Path $dir 'enif-gui.exe'
$cliExe = Join-Path $dir 'enif.exe'
$key = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\enif'

function Run([string]$File, [string[]]$Arguments, [int]$Seconds = 120) {
    $p = Start-Process -FilePath $File -ArgumentList $Arguments -PassThru
    if (!$p.WaitForExit($Seconds * 1000)) { $p.Kill(); throw "$File $Arguments timed out" }
    return $p.ExitCode
}

function Query([string]$Exe, [string]$Option) {
    $out = Join-Path $env:RUNNER_TEMP ("enif-query-" + [guid]::NewGuid().ToString('N') + ".txt")
    $p = Start-Process -FilePath $Exe -ArgumentList $Option -RedirectStandardOutput $out -PassThru -NoNewWindow
    if (!$p.WaitForExit(30000)) { $p.Kill(); throw "$Exe $Option timed out" }
    $txt = if (Test-Path $out) { (Get-Content -LiteralPath $out -Raw).Trim() } else { '' }
    Remove-Item -Force -ErrorAction SilentlyContinue $out
    return $p.ExitCode, $txt
}

function Value([string]$Path, [string]$Name) {
    $item = Get-ItemProperty -LiteralPath $Path -ErrorAction SilentlyContinue
    if ($null -eq $item) { return $null }
    return $item.$Name
}

function Assert-Installed {
    foreach ($f in 'enif-gui.exe', 'enif.exe', 'LICENSE.txt', 'THIRD-PARTY-NOTICES.txt', 'uninstall.exe') {
        if (!(Test-Path -LiteralPath (Join-Path $dir $f))) { throw "$f missing in $dir" }
    }
    if ((Value $key 'DisplayVersion') -ne $Version) {
        throw "DisplayVersion is '$(Value $key 'DisplayVersion')', expected $Version"
    }
    if (!(Test-Path -LiteralPath (Join-Path ([Environment]::GetFolderPath('Programs')) 'Enif.lnk'))) {
        throw 'Start menu shortcut missing'
    }
    $code, $line = Query $guiExe '--version'
    if ($code -ne 0 -or $line -ne "enif-gui $Version") {
        throw "enif-gui --version printed '$line' ($code)"
    }
    $code, $line = Query $cliExe '--version'
    if ($code -ne 0 -or $line -ne "enif $Version") {
        throw "enif --version printed '$line' ($code)"
    }
}

Write-Host '1. Silent install'
if ((Run $Setup @('/S'))) { throw 'Setup failed' }
Assert-Installed

Write-Host '2. Silent reinstall over existing copy (what /UPDATE does)'
if ((Run $Setup @('/S'))) { throw 'Reinstall failed' }
Assert-Installed

Write-Host '3. Locked enif-gui.exe makes silent setup wait ~30 s and fail safely'
$lock = [IO.File]::Open($guiExe, 'Open', 'Read', 'Read')
try {
    $started = Get-Date
    $code = Run $Setup @('/S') 90
    $waited = ((Get-Date) - $started).TotalSeconds
} finally { $lock.Dispose() }
if ($code -eq 0) { throw 'Setup replaced a locked enif-gui.exe' }
if ($waited -lt 25) { throw "Setup gave up after $([int]$waited) s instead of waiting ~30 s" }
Write-Host ("   setup refused with exit code {0} after {1:N0} s" -f $code, $waited)
Assert-Installed

Write-Host '4. Silent uninstall'
if ((Run (Join-Path $dir 'uninstall.exe') @('/S'))) { throw 'Uninstall failed' }
$deadline = (Get-Date).AddSeconds(30)
while ((Test-Path -LiteralPath $guiExe) -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 250 }
if (Test-Path -LiteralPath $guiExe) { throw 'enif-gui.exe still present after uninstall' }
if (Test-Path -LiteralPath $cliExe) { throw 'enif.exe still present after uninstall' }
if (Test-Path -LiteralPath $key) { throw 'Installed apps registry entry still present' }
Write-Host 'Installer lifecycle passed.'
