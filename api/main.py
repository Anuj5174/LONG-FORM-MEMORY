# FastAPI Backend for Long-Form Memory System
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.conversation import ConversationManager
from src.config import GEMINI_API_KEY


app = FastAPI(
    title="Long-Form Memory System",
    description="AI assistant with persistent memory across 1000+ turns",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Session storage
sessions: Dict[str, ConversationManager] = {}


def get_or_create_session(session_id: str) -> ConversationManager:
    """Get existing session or create new one."""
    if session_id not in sessions:
        sessions[session_id] = ConversationManager(session_id=session_id)
    return sessions[session_id]


# Request/Response Models
class MessageRequest(BaseModel):
    message: str
    session_id: str = "default"


class MessageResponse(BaseModel):
    response: str
    turn: int
    extracted_memories: List[Dict[str, Any]]
    active_memories: List[Dict[str, Any]]
    total_memories: int


class MemoryStats(BaseModel):
    total_memories: int
    total_turns: int
    memories_by_type: Dict[str, int]
    most_accessed: List[Dict[str, Any]]


# API Endpoints
@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main demo page."""
    static_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    return FileResponse(static_path)


@app.post("/api/chat", response_model=MessageResponse)
async def chat(request: MessageRequest):
    """Process a chat message with memory."""
    try:
        manager = get_or_create_session(request.session_id)
        result = manager.process_message(request.message)
        return MessageResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/memories/{session_id}")
async def get_memories(session_id: str):
    """Get all memories for a session."""
    if session_id not in sessions:
        return {"memories": [], "count": 0}
    
    manager = sessions[session_id]
    memories = manager.get_all_memories()
    return {"memories": memories, "count": len(memories)}


@app.get("/api/stats/{session_id}", response_model=MemoryStats)
async def get_stats(session_id: str):
    """Get memory statistics for a session."""
    if session_id not in sessions:
        return MemoryStats(
            total_memories=0,
            total_turns=0,
            memories_by_type={},
            most_accessed=[]
        )
    
    manager = sessions[session_id]
    stats = manager.get_memory_stats()
    return MemoryStats(**stats)


@app.post("/api/reset/{session_id}")
async def reset_session(session_id: str):
    """Reset conversation history but keep memories."""
    if session_id in sessions:
        sessions[session_id].reset_conversation()
    return {"status": "ok", "message": "Conversation reset"}


@app.post("/api/clear/{session_id}")
async def clear_session(session_id: str):
    """Clear all memories and conversation history."""
    if session_id in sessions:
        sessions[session_id].clear_all()
        del sessions[session_id]
    return {"status": "ok", "message": "Session cleared"}


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "api_key_configured": bool(GEMINI_API_KEY),
        "active_sessions": len(sessions)
    }


# WebSocket for real-time chat
@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for real-time chat."""
    await websocket.accept()
    manager = get_or_create_session(session_id)
    
    try:
        while True:
            data = await websocket.receive_text()
            result = manager.process_message(data)
            await websocket.send_json(result)
    except WebSocketDisconnect:
        pass


# Mount static files
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
