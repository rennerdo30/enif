# Builds the Windows packages into artifacts/installer:
#   enif-<version>-setup.exe, enif-<version>-windows-x64.zip, SHA256SUMS.txt
# Build only: never installs Enif, never runs the setup, never changes PATH.
#
#   scripts\package.ps1 [-MakeNsis <makensis.exe>] [-BinDir <folder with enif-gui.exe and enif.exe>]
#
# NSIS 3.13 (zlib licence, a build tool, not shipped): scripts/fetch-nsis.ps1
# downloads the pinned portable ZIP. Without -BinDir the release build runs first.
[CmdletBinding()]
param(
    [string]$MakeNsis = $env:ENIF_MAKENSIS,
    [string]$BinDir
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$toml = Get-Content -LiteralPath (Join-Path $root 'Cargo.toml') -Raw
if ($toml -notmatch '(?m)^\[workspace\.package\][\s\S]*?^version\s*=\s*"([^"]+)"') { throw 'No workspace version in Cargo.toml' }
$version = $Matches[1]
if ($version -notmatch '^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-[0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*)?$') { throw "Unexpected version: $version" }
$numeric = "$($Matches[1]).$($Matches[2]).$($Matches[3]).0"

if (!$MakeNsis) {
    $cmd = Get-Command makensis -ErrorAction SilentlyContinue
    if ($cmd) { $MakeNsis = $cmd.Source }
}
if (!$MakeNsis -or !(Test-Path -LiteralPath $MakeNsis -PathType Leaf)) {
    throw "NSIS compiler not found. Pass -MakeNsis <path> or set ENIF_MAKENSIS (see scripts/fetch-nsis.ps1)."
}
Write-Host "enif $version from commit $(& git -C $root rev-parse --short HEAD)"

function Invoke-Bounded([string]$File, [string[]]$Arguments, [int]$Seconds) {
    $info = [Diagnostics.ProcessStartInfo]::new($File)
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $info.WorkingDirectory = $root
    foreach ($a in $Arguments) { $info.ArgumentList.Add($a) }
    $p = [Diagnostics.Process]::Start($info)
    Write-Host "Started PID $($p.Id): $(Split-Path -Leaf $File) (timeout $Seconds s)"
    $out = $p.StandardOutput.ReadToEndAsync()
    $err = $p.StandardError.ReadToEndAsync()
    try {
        if (!$p.WaitForExit($Seconds * 1000)) {
            $p.Kill($true)
            $p.WaitForExit()
            throw "$File timed out after $Seconds s"
        }
        $o = $out.GetAwaiter().GetResult(); if ($o) { Write-Host $o }
        $e = $err.GetAwaiter().GetResult(); if ($e) { Write-Host $e }
        if ($p.ExitCode) { throw "$File failed ($($p.ExitCode))" }
        return $o
    } finally { $p.Dispose() }
}

$cargo = (Get-Command cargo -ErrorAction Stop).Source
if (!$BinDir) {
    Invoke-Bounded $cargo @('build', '--release', '--locked', '-j', '8', '-p', 'enif-gui', '-p', 'enif-cli') 3600 | Out-Null
    $meta = Invoke-Bounded $cargo @('metadata', '--format-version', '1', '--no-deps') 120 | ConvertFrom-Json
    $BinDir = Join-Path $meta.target_directory 'release'
}

$guiExe = Join-Path $BinDir 'enif-gui.exe'
$cliExe = Join-Path $BinDir 'enif.exe'
if (!(Test-Path -LiteralPath $guiExe -PathType Leaf)) { throw "Missing enif-gui.exe in $BinDir" }
if (!(Test-Path -LiteralPath $cliExe -PathType Leaf)) { throw "Missing enif.exe in $BinDir" }

$out = Join-Path $root 'artifacts/installer'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$stage = Join-Path $out ('stage-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage | Out-Null
Copy-Item -LiteralPath $guiExe -Destination $stage
Copy-Item -LiteralPath $cliExe -Destination $stage
Copy-Item -LiteralPath (Join-Path $root 'LICENSE') -Destination (Join-Path $stage 'LICENSE.txt')

$notices = Join-Path $stage 'THIRD-PARTY-NOTICES.txt'
if (Get-Command cargo-about -ErrorAction SilentlyContinue) {
    Invoke-Bounded $cargo @('about', 'generate', '-o', $notices, (Join-Path $root 'about.hbs')) 600 | Out-Null
} else {
    Write-Warning 'cargo-about is not installed: writing a local test notice. Release builds generate the full one in CI.'
    "Third-party notices are generated in CI release builds.`r`nThis is a local test package of Enif $version." | Set-Content -LiteralPath $notices -Encoding utf8
}

$setup = Join-Path $out "enif-$version-setup.exe"
Invoke-Bounded $MakeNsis @('-V3', "-DVERSION=$version", "-DVI_VERSION=$numeric", "-DSRC=$stage", "-DOUTFILE=$setup", (Join-Path $root 'installer/enif.nsi')) 300 | Out-Null
$zip = Join-Path $out "enif-$version-windows-x64.zip"
if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip }
Compress-Archive -Path (Join-Path $stage '*') -DestinationPath $zip
Remove-Item -LiteralPath $stage -Recurse -Force

$lines = foreach ($f in @($setup, $zip)) {
    $h = (Get-FileHash -LiteralPath $f -Algorithm SHA256).Hash.ToLowerInvariant()
    Write-Host ('{0:N0} bytes  {1}' -f (Get-Item -LiteralPath $f).Length, $f)
    "$h  $(Split-Path -Leaf $f)"
}
[IO.File]::WriteAllText((Join-Path $out 'SHA256SUMS.txt'), (($lines -join "`n") + "`n"))
Write-Host "Wrote $(Join-Path $out 'SHA256SUMS.txt')"
