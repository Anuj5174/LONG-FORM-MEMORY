# Conversation Manager - Orchestrates memory-augmented conversations (Gemini version)
import json
import time
from typing import List, Optional, Dict, Any
from datetime import datetime
import google.generativeai as genai

from .config import GEMINI_API_KEY, CONVERSATION_MODEL, MAX_MEMORIES_TO_INJECT
from .models import Memory, ConversationTurn, ConversationContext
from .extraction import MemoryExtractor
from .storage import MemoryStore
from .retrieval import MemoryRetriever


SYSTEM_PROMPT_TEMPLATE = """You are a helpful AI assistant with long-term memory. You can remember information from previous conversations and use it to provide personalized, contextual responses.

{memory_section}

IMPORTANT GUIDELINES:
1. Use the memories naturally in your responses without explicitly mentioning "I remember" unless it adds value
2. If a memory is relevant, apply it subtly to your response
3. Be consistent with previously stated preferences and facts
4. If you're unsure about something from memory, ask for clarification
5. Never make up information that wasn't in the memories

Current Turn: {current_turn}"""


def retry_with_backoff(func, max_retries=3, initial_delay=15):
    """Retry a function with exponential backoff for rate limits."""
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            error_str = str(e).lower()
            if '429' in error_str or 'quota' in error_str or 'rate' in error_str:
                delay = initial_delay * (2 ** attempt)
                print(f"Rate limited. Waiting {delay}s before retry {attempt + 1}/{max_retries}")
                time.sleep(delay)
            else:
                raise e
    raise Exception("Max retries exceeded")


class ConversationManager:
    """
    Orchestrates memory-augmented conversations using Gemini.
    Handles extraction, storage, retrieval, and injection of memories.
    """
    
    def __init__(self, api_key: Optional[str] = None, session_id: str = "default"):
        self.api_key = api_key or GEMINI_API_KEY
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(CONVERSATION_MODEL)
        self.session_id = session_id
        
        # Initialize components
        self.extractor = MemoryExtractor(self.api_key)
        self.memory_store = MemoryStore(self.api_key)
        self.retriever = MemoryRetriever(self.memory_store)
        
        # Conversation state
        self.turn_count = 0
        self.conversation_history: List[ConversationTurn] = []
        self.recent_context_turns = 3  # Number of recent turns to include
    
    def process_message(self, user_message: str) -> Dict[str, Any]:
        """
        Process a user message with full memory pipeline.
        
        Returns:
            Dict containing response, extracted memories, and used memories
        """
        self.turn_count += 1
        current_turn = self.turn_count
        
        # Step 1: Extract memories from user message
        extraction_result = self.extractor.extract(
            user_message, 
            current_turn,
            self._get_recent_context()
        )
        
        # Step 2: Store extracted memories
        stored_memory_ids = []
        for memory in extraction_result.memories:
            memory_id = self.memory_store.store_memory(memory)
            stored_memory_ids.append(memory_id)
        
        # Step 3: Retrieve relevant memories
        retrieval_result = self.retriever.retrieve(
            user_message,
            current_turn,
            top_k=MAX_MEMORIES_TO_INJECT
        )
        
        # Step 4: Generate response with injected memories
        response, used_memory_ids = self._generate_response(
            user_message,
            retrieval_result.memories,
            current_turn
        )
        
        # Step 5: Store conversation turn
        user_turn = ConversationTurn(
            turn_id=current_turn,
            role="user",
            content=user_message,
            extracted_memories=stored_memory_ids
        )
        self.conversation_history.append(user_turn)
        
        assistant_turn = ConversationTurn(
            turn_id=current_turn,
            role="assistant",
            content=response,
            active_memories=used_memory_ids
        )
        self.conversation_history.append(assistant_turn)
        
        return {
            "response": response,
            "turn": current_turn,
            "extracted_memories": [m.to_storage_dict() for m in extraction_result.memories],
            "active_memories": [
                {
                    "memory_id": m.memory_id,
                    "content": f"{m.key}: {m.value}",
                    "origin_turn": m.source_turn,
                    "relevance_score": retrieval_result.scores[i] if i < len(retrieval_result.scores) else 0
                }
                for i, m in enumerate(retrieval_result.memories)
            ],
            "total_memories": self.memory_store.count()
        }
    
    def _generate_response(
        self, 
        user_message: str, 
        relevant_memories: List[Memory],
        current_turn: int
    ) -> tuple[str, List[str]]:
        """Generate LLM response with memory injection using Gemini."""
        
        # Format memory section for system prompt
        memory_section = self._format_memory_section(relevant_memories)
        
        # Build system prompt
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            memory_section=memory_section,
            current_turn=current_turn
        )
        
        # Build conversation history for Gemini
        contents = [
            {"role": "user", "parts": [system_prompt]},
            {"role": "model", "parts": ["I understand. I will use the provided memories to give personalized responses."]}
        ]
        
        # Add recent conversation history (limited)
        for turn in self.conversation_history[-self.recent_context_turns * 2:]:
            role = "user" if turn.role == "user" else "model"
            contents.append({
                "role": role,
                "parts": [turn.content]
            })
        
        # Add current user message
        contents.append({"role": "user", "parts": [user_message]})
        
        # Generate response with retry logic
        def make_request():
            return self.model.generate_content(
                contents,
                generation_config=genai.GenerationConfig(
                    temperature=0.7,
                    max_output_tokens=1024
                )
            )
        
        try:
            response = retry_with_backoff(make_request)
            assistant_response = response.text
            used_memory_ids = [m.memory_id for m in relevant_memories]
            
            return assistant_response, used_memory_ids
            
        except Exception as e:
            return f"I apologize, but I encountered an error: {str(e)}", []
    
    def _format_memory_section(self, memories: List[Memory]) -> str:
        """Format memories for injection into system prompt."""
        if not memories:
            return "No relevant memories from previous interactions."
        
        lines = ["## Active Memories from Previous Interactions:"]
        for i, memory in enumerate(memories, 1):
            lines.append(f"{i}. [{memory.memory_type.upper()}] {memory.key}: {memory.value} (from turn {memory.source_turn})")
        
        return "\n".join(lines)
    
    def _get_recent_context(self) -> str:
        """Get recent conversation context for extraction."""
        if not self.conversation_history:
            return ""
        
        recent = self.conversation_history[-self.recent_context_turns * 2:]
        lines = []
        for turn in recent:
            lines.append(f"{turn.role.upper()}: {turn.content}")
        
        return "\n".join(lines)
    
    def get_all_memories(self) -> List[Dict[str, Any]]:
        """Get all stored memories."""
        memories = self.memory_store.get_all()
        return [m.to_storage_dict() for m in memories]
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get statistics about stored memories."""
        memories = self.memory_store.get_all()
        
        type_counts = {}
        for m in memories:
            type_counts[m.memory_type] = type_counts.get(m.memory_type, 0) + 1
        
        return {
            "total_memories": len(memories),
            "total_turns": self.turn_count,
            "memories_by_type": type_counts,
            "most_accessed": [
                {"key": m.key, "value": m.value, "access_count": m.access_count}
                for m in sorted(memories, key=lambda x: x.access_count, reverse=True)[:5]
            ]
        }
    
    def reset_conversation(self):
        """Reset conversation history but keep memories."""
        self.conversation_history = []
        self.turn_count = 0
    
    def clear_all(self):
        """Clear all memories and conversation history."""
        self.memory_store.clear()
        self.conversation_history = []
        self.turn_count = 0
