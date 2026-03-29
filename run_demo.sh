#!/usr/bin/env bash
set -e

echo "============================================================"
echo "  Long-Form Memory System - Automated Demo"
echo "============================================================"
echo ""

# Check for Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed."
    echo "Please install Python 3.10+ from https://www.python.org/"
    exit 1
fi

# Install dependencies
echo "[1/3] Installing dependencies..."
pip install -r requirements.txt --quiet
echo ""

# Check for .env
if [ ! -f .env ]; then
    echo "ERROR: .env file not found!"
    echo "Create a .env file with: GEMINI_API_KEY=your-key-here"
    echo "Get your key from: https://aistudio.google.com/app/apikey"
    exit 1
fi

# Run the demo
echo "[2/3] Running end-to-end memory pipeline demo..."
echo ""
python3 run_demo.py

echo ""
echo "[3/3] Demo complete! You can also try:"
echo "  - python3 run.py          (start the web UI)"
echo "  - python3 tests/test_harness.py --full  (1000-turn test)"
echo ""
