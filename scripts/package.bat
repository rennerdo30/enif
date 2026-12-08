@echo off
rem Build Windows setup and portable zip into artifacts\installer\.
setlocal
pwsh -NoProfile -ExecutionPolicy Bypass -File "%~dp0package.ps1" %*
exit /b %ERRORLEVEL%
