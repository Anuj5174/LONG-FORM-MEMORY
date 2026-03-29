@echo off
echo ============================================================
echo   Long-Form Memory System - Automated Demo
echo ============================================================
echo.

:: Check for Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Python is not installed or not in PATH.
    echo Please install Python 3.10+ from https://www.python.org/
    pause
    exit /b 1
)

:: Install dependencies
echo [1/3] Installing dependencies...
pip install -r requirements.txt --quiet
echo.

:: Check for .env
if not exist .env (
    echo ERROR: .env file not found!
    echo Create a .env file with: GEMINI_API_KEY=your-key-here
    echo Get your key from: https://aistudio.google.com/app/apikey
    pause
    exit /b 1
)

:: Run the demo
echo [2/3] Running end-to-end memory pipeline demo...
echo.
python run_demo.py

echo.
echo [3/3] Demo complete! You can also try:
echo   - python run.py          (start the web UI)
echo   - python tests/test_harness.py --full  (1000-turn test)
echo.
pause
