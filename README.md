# 🧠 Long-Form Memory System

An AI assistant with **persistent memory across 1000+ conversation turns**, powered by Google Gemini and hybrid retrieval (semantic + keyword search).

Unlike standard LLMs that forget context after a few turns, this system **extracts, stores, and retrieves** important information — preferences, facts, commitments, and more — so the AI remembers everything about you, forever.

---

## ✨ Key Features

- **Automatic Memory Extraction** — Uses Gemini to identify and classify memories (preferences, facts, entities, commitments, instructions, constraints)
- **Hybrid Retrieval** — Combines semantic vector search (ChromaDB) with keyword matching for accurate recall
- **Intelligent Ranking** — Multi-factor relevance scoring: semantic similarity (40%) + confidence (20%) + importance (20%) + recency/usage (20%)
- **Persistent Storage** — Dual storage with ChromaDB (vector search) + SQLite (structured queries)
- **Local Embeddings** — Hash-based embeddings with no external API calls — fast and free
- **Web UI** — Interactive chat interface with real-time memory visualization
- **WebSocket Support** — Real-time chat via WebSocket endpoint
- **Session Management** — Multiple independent conversation sessions

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────┐
│                   FastAPI Server                 │
│              (api/main.py — Web UI)              │
├──────────────────────────────────────────────────┤
│            ConversationManager (src/)            │
│  ┌────────────┐ ┌────────────┐ ┌──────────────┐ │
│  │ Extraction │ │ Retrieval  │ │   Storage    │ │
│  │  (Gemini)  │ │  (Hybrid)  │ │ ChromaDB +   │ │
│  │            │ │ Sem + KW   │ │   SQLite     │ │
│  └────────────┘ └────────────┘ └──────────────┘ │
└──────────────────────────────────────────────────┘
```

### Core Modules

| Module | File | Description |
|--------|------|-------------|
| **Config** | `src/config.py` | Gemini API keys, model selection, memory thresholds |
| **Models** | `src/models.py` | Pydantic data models (Memory, ConversationTurn, etc.) |
| **Extraction** | `src/extraction.py` | Gemini-powered memory extraction from messages |
| **Retrieval** | `src/retrieval.py` | Hybrid semantic + keyword search with relevance ranking |
| **Storage** | `src/storage.py` | ChromaDB vector store + SQLite structured store |
| **Conversation** | `src/conversation.py` | Orchestrates the full memory-augmented pipeline |
| **API** | `api/main.py` | FastAPI REST + WebSocket endpoints |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- A [Google Gemini API key](https://aistudio.google.com/app/apikey)

### Setup

1. **Clone the repository**
   ```bash
   git clone <repo-url>
   cd Hackathon
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure your API key**

   Create a `.env` file in the project root:
   ```
   GEMINI_API_KEY=your-gemini-api-key-here
   ```

4. **Run the app**
   ```bash
   python run.py
   ```
   The web UI will open automatically at **http://localhost:8000**.

### Windows Quick Demo

Double-click `run_demo.bat` to install dependencies and run the end-to-end demo automatically.

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web UI |
| `POST` | `/api/chat` | Send a chat message with memory |
| `GET` | `/api/memories/{session_id}` | Get all memories for a session |
| `GET` | `/api/stats/{session_id}` | Get memory statistics |
| `POST` | `/api/reset/{session_id}` | Reset conversation (keep memories) |
| `POST` | `/api/clear/{session_id}` | Clear all memories and history |
| `GET` | `/api/health` | Health check |
| `WS` | `/ws/{session_id}` | WebSocket real-time chat |

---

## 🧪 Testing

Run the full 1000-turn test harness:
```bash
python tests/test_harness.py --full
```

---

## 📁 Project Structure

```
Hackathon/
├── api/
│   ├── main.py              # FastAPI server & endpoints
│   └── static/              # Web UI assets
├── src/
│   ├── config.py            # Configuration & environment
│   ├── models.py            # Pydantic data models
│   ├── extraction.py        # Gemini memory extraction
│   ├── retrieval.py         # Hybrid retrieval & ranking
│   ├── storage.py           # ChromaDB + SQLite storage
│   └── conversation.py      # Conversation orchestrator
├── tests/
│   └── test_harness.py      # 1000-turn test harness
├── data/                    # Runtime data (ChromaDB, SQLite)
├── run.py                   # Start the web server
├── run_demo.py              # End-to-end demo script
├── run_demo.bat             # Windows quick demo
├── run_demo.sh              # Linux/Mac quick demo
├── requirements.txt         # Python dependencies
└── .env                     # API key (create this)
```

---

## 🔧 Configuration

Key settings in `src/config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `EXTRACTION_MODEL` | `models/gemini-2.5-flash` | Model for memory extraction |
| `CONVERSATION_MODEL` | `models/gemini-2.5-flash` | Model for conversation |
| `MAX_MEMORIES_TO_INJECT` | `5` | Max memories injected per turn |
| `MEMORY_CONFIDENCE_THRESHOLD` | `0.7` | Minimum confidence to store a memory |
| `RETRIEVAL_TOP_K` | `10` | Candidates to consider before ranking |

---

## 📝 Memory Types

| Type | Example |
|------|---------|
| **preference** | "I prefer Kannada language" |
| **fact** | "I work at Google" |
| **entity** | "My friend Rahul is a doctor" |
| **commitment** | "Meeting scheduled for Friday" |
| **instruction** | "Always respond in bullet points" |
| **constraint** | "Don't call me before 11 AM" |

---

## 📄 License

This project was built for a hackathon.
