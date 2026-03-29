# Run the Long-Form Memory System
import os
import sys
import webbrowser
import time
from threading import Timer

def open_browser():
    """Open browser after server starts."""
    time.sleep(2)
    webbrowser.open("http://localhost:8000")

if __name__ == "__main__":
    # Check for API key
    from dotenv import load_dotenv
    load_dotenv()
    
    if not os.getenv("GEMINI_API_KEY"):
        print("="*50)
        print("ERROR: Gemini API key not found!")
        print("="*50)
        print()
        print("Please set your Gemini API key:")
        print("1. Create a .env file in this directory")
        print("2. Add: GEMINI_API_KEY=your-key-here")
        print()
        print("Get your key from: https://aistudio.google.com/app/apikey")
        print()
        sys.exit(1)
    
    print("="*50)
    print(" 🧠 Long-Form Memory System")
    print("="*50)
    print()
    print("Starting server at http://localhost:8000")
    print("Opening browser...")
    print()
    print("Press Ctrl+C to stop")
    print()
    
    # Open browser after delay
    Timer(2, open_browser).start()
    
    # Start server
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
