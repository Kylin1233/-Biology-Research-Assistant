@echo off
chcp 65001 >nul 2>&1
title BioCopilot Research Assistant
color 0B

echo.
echo   ============================================
echo        BioCopilot Research Assistant
echo        LangChain Multi-Agent System
echo   ============================================
echo.

cd /d "%~dp0"

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo   [ERROR] Python not found. Please install Python 3.10+
    pause
    exit /b 1
)

:: Install dependencies if needed
python -c "import fastapi; import langchain_openai" >nul 2>&1
if errorlevel 1 (
    echo   Installing dependencies...
    pip install fastapi uvicorn langchain-openai --quiet
    echo   Dependencies installed.
    echo.
)

echo   Starting server...
echo   Open: http://localhost:8000
echo.
echo   Press Ctrl+C to stop.
echo   ============================================
echo.

:: Open browser after 2 seconds
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://localhost:8000"

:: Start server
set PYTHONIOENCODING=utf-8
python server.py

pause
