@echo off
title Spam Email Detection Web App
echo ========================================================
echo        Starting Spam Email Detection Web Application
echo ========================================================
echo.

cd /d "C:\Spam email detection"

:: Check python executable
where python >nul 2>nul
if %errorlevel% neq 0 (
    set "PY_CMD=py"
) else (
    set "PY_CMD=python"
)

echo Starting server...
start http://127.0.0.1:5000
%PY_CMD% app.py

pause
