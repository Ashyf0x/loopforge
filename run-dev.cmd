@echo off
rem Double-click wrapper for run-dev.ps1 (same arguments).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run-dev.ps1" %*
if "%~1"=="" pause
