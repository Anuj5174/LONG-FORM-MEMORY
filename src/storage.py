# Memory Storage - Vector DB + SQLite for hybrid storage (Simple local embeddings)
import os
import json
import sqlite3
import hashlib
from typing import List, Optional, Tuple
from datetime import datetime
import chromadb
from chromadb.config import Settings

from .config import (
    CHROMA_PERSIST_DIR, 
    SQLITE_DB_PATH
)
from .models import Memory


class SimpleEmbedding:
    """
    Simple local embedding using TF-IDF style approach.
    No external API calls required - fast and free!
    """
    
    def __init__(self):
        self.dimension = 384  # Fixed dimension for compatibility
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization."""
        import re
        text = text.lower()
        tokens = re.findall(r'\b\w+\b', text)
        return tokens
    
    def _hash_token(self, token: str, dim: int = 384) -> int:
        """Hash a token to a dimension index."""
        return int(hashlib.md5(token.encode()).hexdigest(), 16) % dim
    
    def embed(self, text: str) -> List[float]:
        """Generate a simple hash-based embedding."""
        tokens = self._tokenize(text)
        embedding = [0.0] * self.dimension
        
        for i, token in enumerate(tokens):
            idx = self._hash_token(token)
            # Use position-weighted contribution
            weight = 1.0 / (1 + i * 0.1)
            embedding[idx] += weight
        
        # Normalize
        magnitude = sum(x * x for x in embedding) ** 0.5
        if magnitude > 0:
            embedding = [x / magnitude for x in embedding]
        
        return embedding
    
    def embed_query(self, text: str) -> List[float]:
        """Same as embed for queries."""
        return self.embed(text)


class VectorStore:
    """ChromaDB-based vector storage for semantic search."""
    
    def __init__(self, persist_dir: str = CHROMA_PERSIST_DIR, collection_name: str = "memories"):
        os.makedirs(persist_dir, exist_ok=True)
        
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False)
        )
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_memory(self, memory: Memory, embedding: List[float]):
        """Add a memory to the vector store."""
        self.collection.add(
            ids=[memory.memory_id],
            embeddings=[embedding],
            metadatas=[{
                "memory_type": memory.memory_type,
                "key": memory.key,
                "value": memory.value,
                "source_turn": memory.source_turn,
                "confidence": memory.confidence,
                "importance": memory.importance
            }],
            documents=[f"{memory.key}: {memory.value}"]
        )
    
    def search(self, query_embedding: List[float], top_k: int = 10) -> List[Tuple[str, float, dict]]:
        """Search for similar memories."""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["metadatas", "distances", "documents"]
        )
        
        output = []
        if results["ids"] and results["ids"][0]:
            for i, memory_id in enumerate(results["ids"][0]):
                distance = results["distances"][0][i] if results["distances"] else 0
                metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                output.append((memory_id, 1 - distance, metadata))
        
        return output
    
    def delete_memory(self, memory_id: str):
        """Delete a memory from the vector store."""
        self.collection.delete(ids=[memory_id])
    
    def count(self) -> int:
        """Get total number of memories in the store."""
        return self.collection.count()
    
    def clear(self):
        """Clear all memories from the store."""
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": "cosine"}
        )


class StructuredStore:
    """SQLite-based storage for structured memory retrieval and persistence."""
    
    def __init__(self, db_path: str = SQLITE_DB_PATH):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self._init_db()
    
    def _init_db(self):
        """Initialize database schema."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    memory_type TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    source_turn INTEGER NOT NULL,
                    source_text TEXT,
                    confidence REAL NOT NULL,
                    importance REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    last_accessed_at TEXT,
                    access_count INTEGER DEFAULT 0,
                    last_used_turn INTEGER
                )
            """)
            
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memory_type ON memories(memory_type)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memory_key ON memories(key)")
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    turn_id INTEGER PRIMARY KEY,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    active_memories TEXT,
                    extracted_memories TEXT
                )
            """)
            
            conn.commit()
    
    def save_memory(self, memory: Memory):
        """Save a memory to the database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO memories 
                (memory_id, memory_type, key, value, source_turn, source_text, 
                 confidence, importance, created_at, last_accessed_at, access_count, last_used_turn)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                memory.memory_id,
                memory.memory_type,
                memory.key,
                memory.value,
                memory.source_turn,
                memory.source_text,
                memory.confidence,
                memory.importance,
                memory.created_at.isoformat(),
                memory.last_accessed_at.isoformat() if memory.last_accessed_at else None,
                memory.access_count,
                memory.last_used_turn
            ))
            conn.commit()
    
    def get_memory(self, memory_id: str) -> Optional[Memory]:
        """Retrieve a memory by ID."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?",
                (memory_id,)
            )
            row = cursor.fetchone()
            
            if row:
                return self._row_to_memory(row)
            return None
    
    def get_memories_by_type(self, memory_type: str) -> List[Memory]:
        """Get all memories of a specific type."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM memories WHERE memory_type = ? ORDER BY importance DESC",
                (memory_type,)
            )
            return [self._row_to_memory(row) for row in cursor.fetchall()]
    
    def search_memories_by_key(self, keyword: str) -> List[Memory]:
        """Search memories by key pattern (fuzzy match)."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM memories WHERE key LIKE ? OR value LIKE ?",
                (f"%{keyword}%", f"%{keyword}%")
            )
            return [self._row_to_memory(row) for row in cursor.fetchall()]
    
    def update_access(self, memory_id: str, turn_number: int):
        """Update access tracking for a memory."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                UPDATE memories 
                SET last_accessed_at = ?, access_count = access_count + 1, last_used_turn = ?
                WHERE memory_id = ?
            """, (datetime.now().isoformat(), turn_number, memory_id))
            conn.commit()
    
    def get_all_memories(self) -> List[Memory]:
        """Get all stored memories."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("SELECT * FROM memories ORDER BY source_turn ASC")
            return [self._row_to_memory(row) for row in cursor.fetchall()]
    
    def delete_memory(self, memory_id: str):
        """Delete a memory."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM memories WHERE memory_id = ?", (memory_id,))
            conn.commit()
    
    def clear(self):
        """Clear all memories."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM memories")
            conn.execute("DELETE FROM conversation_turns")
            conn.commit()
    
    def count(self) -> int:
        """Get total number of memories."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM memories")
            return cursor.fetchone()[0]
    
    def _row_to_memory(self, row: sqlite3.Row) -> Memory:
        """Convert database row to Memory object."""
        return Memory(
            memory_id=row["memory_id"],
            memory_type=row["memory_type"],
            key=row["key"],
            value=row["value"],
            source_turn=row["source_turn"],
            source_text=row["source_text"] or "",
            confidence=row["confidence"],
            importance=row["importance"],
            created_at=datetime.fromisoformat(row["created_at"]),
            last_accessed_at=datetime.fromisoformat(row["last_accessed_at"]) if row["last_accessed_at"] else None,
            access_count=row["access_count"],
            last_used_turn=row["last_used_turn"]
        )


class MemoryStore:
    """Unified memory storage combining vector and structured stores."""
    
    def __init__(self, api_key: Optional[str] = None):
        self.embedding_service = SimpleEmbedding()  # Use local embeddings
        self.vector_store = VectorStore()
        self.structured_store = StructuredStore()
    
    def store_memory(self, memory: Memory) -> str:
        """Store a memory in both vector and structured stores."""
        embedding_text = f"{memory.memory_type}: {memory.key} - {memory.value}"
        embedding = self.embedding_service.embed(embedding_text)
        memory.embedding = embedding
        
        self.vector_store.add_memory(memory, embedding)
        self.structured_store.save_memory(memory)
        
        return memory.memory_id
    
    def get_memory(self, memory_id: str) -> Optional[Memory]:
        """Retrieve a memory by ID."""
        return self.structured_store.get_memory(memory_id)
    
    def semantic_search(self, query: str, top_k: int = 10) -> List[Tuple[Memory, float]]:
        """Search memories by semantic similarity."""
        query_embedding = self.embedding_service.embed_query(query)
        results = self.vector_store.search(query_embedding, top_k)
        
        memories_with_scores = []
        for memory_id, score, _ in results:
            memory = self.structured_store.get_memory(memory_id)
            if memory:
                memories_with_scores.append((memory, score))
        
        return memories_with_scores
    
    def keyword_search(self, keyword: str) -> List[Memory]:
        """Search memories by keyword."""
        return self.structured_store.search_memories_by_key(keyword)
    
    def get_by_type(self, memory_type: str) -> List[Memory]:
        """Get all memories of a type."""
        return self.structured_store.get_memories_by_type(memory_type)
    
    def update_access(self, memory_id: str, turn_number: int):
        """Update access tracking."""
        self.structured_store.update_access(memory_id, turn_number)
    
    def get_all(self) -> List[Memory]:
        """Get all memories."""
        return self.structured_store.get_all_memories()
    
    def count(self) -> int:
        """Get total number of memories."""
        return self.structured_store.count()
    
    def clear(self):
        """Clear all memories."""
        self.vector_store.clear()
        self.structured_store.clear()
