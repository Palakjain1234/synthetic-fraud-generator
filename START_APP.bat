@echo off
title FraudSynth - Synthetic Data Generator
color 0B
cls

echo ============================================================
echo   FraudSynth - Synthetic Data Generator
echo   Presentation Demo Launcher
echo ============================================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python 3.8+ first.
    pause
    exit /b 1
)

echo [1/3] Checking dependencies...
pip install flask pandas numpy scipy werkzeug sdv --quiet --no-warn-script-location 2>nul
echo      Done.
echo.

echo [2/3] Creating required directories...
if not exist "data\uploads"   mkdir "data\uploads"
if not exist "data\synthetic" mkdir "data\synthetic"
echo      Done.
echo.

echo [3/3] Starting FraudSynth web server...
echo.
echo ============================================================
echo   App is running at:   http://localhost:5000
echo   Demo login:          demo@fraudsynth.com
echo   Demo password:       demo123
echo   Demo data file:      data\uploads\demo_fraud_transactions.csv
echo ============================================================
echo.
echo   Press Ctrl+C to stop the server.
echo.

python web_app.py
pause
