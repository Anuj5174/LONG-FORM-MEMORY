# Configuration for Long-Form Memory System (Google Gemini)
import os
from dotenv import load_dotenv

load_dotenv()

# Google Gemini Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Model Configuration (Gemini models)
EXTRACTION_MODEL = "models/gemini-2.5-flash"  # For memory extraction
CONVERSATION_MODEL = "models/gemini-2.5-flash"  # For main conversation
EMBEDDING_MODEL = "text-embedding-004"  # Not used (using local embeddings)

# Memory Configuration
MAX_MEMORIES_TO_INJECT = 5  # Max memories to inject per turn
MEMORY_CONFIDENCE_THRESHOLD = 0.7  # Minimum confidence to store memory
RETRIEVAL_TOP_K = 10  # Top K memories to consider before ranking

# Storage Configuration
CHROMA_PERSIST_DIR = "./data/chroma_db"
SQLITE_DB_PATH = "./data/memories.db"

# Embedding Configuration
EMBEDDING_DIMENSION = 768  # Gemini embedding dimension
