@echo off
setlocal
title InsurAI — Insurance Assessment Platform

set "PROJECT_DIR=%~dp0"
set "BACKEND_DIR=%PROJECT_DIR%backend"
set "FRONTEND_DIR=%PROJECT_DIR%frontend"
set "VENV_PYTHON=%BACKEND_DIR%\venv\Scripts\python.exe"
if not defined HF_HOME set "HF_HOME=%USERPROFILE%\.cache\huggingface"

where python >nul 2>nul
if errorlevel 1 (
    echo Python 3.10 or newer is required.
    exit /b 1
)

cd /d "%PROJECT_DIR%"
python scripts\bootstrap.py
if errorlevel 1 exit /b 1
python scripts\bootstrap.py --ports-only
if errorlevel 1 exit /b 1

echo Starting backend at http://127.0.0.1:8000 ...
start "InsurAI Backend" /D "%BACKEND_DIR%" "%VENV_PYTHON%" -m uvicorn app.main:app --port 8000 --host 127.0.0.1

echo Starting frontend at http://127.0.0.1:5173 ...
start "InsurAI Frontend" /D "%FRONTEND_DIR%" cmd /k npm run dev -- --host 127.0.0.1 --port 5173

echo.
echo InsurAI launched. Close the backend and frontend windows to stop services.
echo API docs: http://127.0.0.1:8000/api/docs
endlocal
