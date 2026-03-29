# Memory Models - Data structures for long-form memory
from pydantic import BaseModel, Field
from typing import Optional, List, Literal
from datetime import datetime
import uuid


class Memory(BaseModel):
    """Represents a single memory unit extracted from conversation."""
    
    memory_id: str = Field(default_factory=lambda: f"mem_{uuid.uuid4().hex[:8]}")
    
    # Memory type classification
    memory_type: Literal["preference", "fact", "entity", "commitment", "instruction", "constraint"]
    
    # Core content
    key: str  # What this memory is about (e.g., "language_preference", "call_time")
    value: str  # The actual content (e.g., "Kannada", "after 11 AM")
    
    # Context and source
    source_turn: int  # Which turn this was extracted from
    source_text: str  # Original text that generated this memory
    
    # Confidence and importance
    confidence: float = Field(ge=0.0, le=1.0)  # Extraction confidence
    importance: float = Field(default=0.5, ge=0.0, le=1.0)  # How important this memory is
    
    # Timestamps and usage tracking
    created_at: datetime = Field(default_factory=datetime.now)
    last_accessed_at: Optional[datetime] = None
    access_count: int = 0
    last_used_turn: Optional[int] = None
    
    # Embedding (stored separately in vector DB)
    embedding: Optional[List[float]] = None
    
    def to_injection_string(self) -> str:
        """Format memory for injection into LLM context."""
        return f"[{self.memory_type.upper()}] {self.key}: {self.value} (from turn {self.source_turn})"
    
    def to_storage_dict(self) -> dict:
        """Convert to dictionary for storage, excluding embedding."""
        data = self.model_dump()
        data.pop("embedding", None)
        data["created_at"] = self.created_at.isoformat()
        if self.last_accessed_at:
            data["last_accessed_at"] = self.last_accessed_at.isoformat()
        return data


class ConversationTurn(BaseModel):
    """Represents a single turn in the conversation."""
    
    turn_id: int
    role: Literal["user", "assistant", "system"]
    content: str
    timestamp: datetime = Field(default_factory=datetime.now)
    
    # Memories that influenced this turn's response
    active_memories: List[str] = []  # List of memory_ids
    
    # Memories extracted from this turn
    extracted_memories: List[str] = []  # List of memory_ids


class MemoryExtractionResult(BaseModel):
    """Result of extracting memories from a message."""
    
    memories: List[Memory]
    raw_extraction: str  # Raw LLM output for debugging


class MemoryRetrievalResult(BaseModel):
    """Result of retrieving relevant memories."""
    
    memories: List[Memory]
    scores: List[float]  # Relevance scores
    retrieval_method: str  # "semantic", "keyword", or "hybrid"


class ConversationContext(BaseModel):
    """Current conversation context for inference."""
    
    current_turn: int
    user_message: str
    injected_memories: List[Memory]
    recent_turns: List[ConversationTurn]  # Last N turns for context
