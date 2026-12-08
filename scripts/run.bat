@echo off
rem Build and launch Enif (desktop GUI by default, or CLI with `cli ...`).
rem Usage:
rem   scripts\run.bat [--release]
rem   scripts\run.bat [--release] cli <enif args...>
rem Examples:
rem   scripts\run.bat
rem   scripts\run.bat --release
rem   scripts\run.bat cli serve
rem   scripts\run.bat cli hw
setlocal
cd /d "%~dp0.."

set "PROFILE="
if /i "%~1"=="--release" (
    set "PROFILE=--release"
    shift
)

if /i "%~1"=="cli" (
    shift
    goto collect_cli
)

cargo run --package enif-gui %PROFILE%
exit /b %ERRORLEVEL%

:collect_cli
set "ARGS="
:loop_cli
if "%~1"=="" goto run_cli
set ARGS=%ARGS% %1
shift
goto loop_cli

:run_cli
cargo run --package enif-cli %PROFILE% -- %ARGS%
exit /b %ERRORLEVEL%
