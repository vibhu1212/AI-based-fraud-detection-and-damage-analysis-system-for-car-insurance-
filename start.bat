@echo off
setlocal
title InsurAI — Insurance Assessment Platform

set "PROJECT_DIR=%~dp0"
set "BACKEND_DIR=%PROJECT_DIR%backend"
set "FRONTEND_DIR=%PROJECT_DIR%frontend"
set "VENV_PYTHON=%BACKEND_DIR%\venv\Scripts\python.exe"
if not defined HF_HOME set "HF_HOME=%USERPROFILE%\.cache\huggingface"

set "BOOTSTRAP_PYTHON=python"
where python >nul 2>nul
if errorlevel 1 (
    where py >nul 2>nul
    if errorlevel 1 (
        echo Python 3.10, 3.11, or 3.12 is required. Python 3.13 is not currently supported.
        echo Install Python 3.12 and enable the Python launcher, then rerun start.bat.
        exit /b 1
    )
    set "BOOTSTRAP_PYTHON=py -3.12"
)

cd /d "%PROJECT_DIR%"
%BOOTSTRAP_PYTHON% scripts\sync_repository.py
if errorlevel 1 exit /b 1
%BOOTSTRAP_PYTHON% scripts\bootstrap.py
if errorlevel 1 exit /b 1
%BOOTSTRAP_PYTHON% scripts\bootstrap.py --ports-only
if errorlevel 1 exit /b 1

echo Starting backend at http://127.0.0.1:8000 ...
start "InsurAI Backend" /D "%BACKEND_DIR%" cmd /k ""%VENV_PYTHON%" -m uvicorn app.main:app --port 8000 --host 127.0.0.1"
"%VENV_PYTHON%" "%PROJECT_DIR%scripts\wait_for_backend.py" --timeout 60
if errorlevel 1 (
    echo Backend startup failed. Read the InsurAI Backend window for the Python traceback.
    exit /b 1
)

echo Starting frontend at http://127.0.0.1:5173 ...
start "InsurAI Frontend" /D "%FRONTEND_DIR%" cmd /k npm run dev -- --host 127.0.0.1 --port 5173

echo.
echo InsurAI launched. Close the backend and frontend windows to stop services.
echo API docs: http://127.0.0.1:8000/api/docs
endlocal
