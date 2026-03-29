# Memory Retrieval - Hybrid retrieval with relevance ranking
from typing import List, Tuple, Optional
from datetime import datetime
from .models import Memory, MemoryRetrievalResult
from .storage import MemoryStore
from .config import RETRIEVAL_TOP_K, MAX_MEMORIES_TO_INJECT


class MemoryRetriever:
    """
    Hybrid memory retrieval system combining semantic and keyword search
    with intelligent relevance ranking.
    """
    
    def __init__(self, memory_store: MemoryStore):
        self.store = memory_store
    
    def retrieve(
        self, 
        query: str, 
        current_turn: int,
        top_k: int = MAX_MEMORIES_TO_INJECT,
        include_types: Optional[List[str]] = None
    ) -> MemoryRetrievalResult:
        """
        Retrieve relevant memories for a query using hybrid search.
        
        Args:
            query: The current user message
            current_turn: Current turn number
            top_k: Number of memories to return
            include_types: Optional filter for memory types
            
        Returns:
            MemoryRetrievalResult with ranked memories
        """
        # Step 1: Semantic search
        semantic_results = self.store.semantic_search(query, RETRIEVAL_TOP_K)
        
        # Step 2: Keyword search for exact matches
        keywords = self._extract_keywords(query)
        keyword_results = []
        for kw in keywords:
            keyword_results.extend(self.store.keyword_search(kw))
        
        # Step 3: Combine and rank
        all_memories = {}  # memory_id -> (memory, semantic_score)
        
        # Add semantic results
        for memory, score in semantic_results:
            all_memories[memory.memory_id] = (memory, score)
        
        # Add/boost keyword results
        for memory in keyword_results:
            if memory.memory_id in all_memories:
                # Boost score for keyword match
                existing_mem, existing_score = all_memories[memory.memory_id]
                all_memories[memory.memory_id] = (existing_mem, min(existing_score + 0.2, 1.0))
            else:
                # Add with base keyword score
                all_memories[memory.memory_id] = (memory, 0.6)
        
        # Step 4: Apply ranking formula
        ranked = []
        for memory_id, (memory, base_score) in all_memories.items():
            # Apply type filter if specified
            if include_types and memory.memory_type not in include_types:
                continue
            
            final_score = self._calculate_relevance_score(
                memory, base_score, current_turn
            )
            ranked.append((memory, final_score))
        
        # Step 5: Sort by score and take top K
        ranked.sort(key=lambda x: x[1], reverse=True)
        top_memories = ranked[:top_k]
        
        # Update access tracking for retrieved memories
        for memory, _ in top_memories:
            self.store.update_access(memory.memory_id, current_turn)
        
        return MemoryRetrievalResult(
            memories=[m for m, _ in top_memories],
            scores=[s for _, s in top_memories],
            retrieval_method="hybrid"
        )
    
    def _calculate_relevance_score(
        self, 
        memory: Memory, 
        base_score: float, 
        current_turn: int
    ) -> float:
        """
        Calculate final relevance score using multiple factors.
        
        Factors:
        - Base semantic/keyword score (40%)
        - Confidence score (20%)
        - Importance score (20%)
        - Recency/usage patterns (20%)
        """
        # Base score from retrieval
        semantic_component = base_score * 0.4
        
        # Confidence factor
        confidence_component = memory.confidence * 0.2
        
        # Importance factor
        importance_component = memory.importance * 0.2
        
        # Usage/recency factor
        usage_score = self._calculate_usage_score(memory, current_turn)
        usage_component = usage_score * 0.2
        
        return semantic_component + confidence_component + importance_component + usage_component
    
    def _calculate_usage_score(self, memory: Memory, current_turn: int) -> float:
        """
        Calculate usage-based score.
        
        - More recent memories get slightly higher scores
        - Frequently accessed memories get boosted
        - Very old, never-accessed memories get lower scores
        """
        # Turn distance factor (closer = higher score)
        turn_distance = current_turn - memory.source_turn
        recency_score = 1.0 / (1.0 + turn_distance * 0.01)  # Decay slowly
        
        # Access frequency factor
        access_factor = min(memory.access_count * 0.1, 0.5)  # Cap at 0.5
        
        # Combine
        return recency_score * 0.7 + access_factor * 0.3
    
    def _extract_keywords(self, query: str) -> List[str]:
        """
        Extract important keywords from query for keyword search.
        Simple implementation - can be enhanced with NLP.
        """
        # Remove common stop words
        stop_words = {
            'i', 'me', 'my', 'we', 'our', 'you', 'your', 'he', 'she', 'it',
            'they', 'them', 'what', 'which', 'who', 'this', 'that', 'these',
            'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has',
            'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may',
            'can', 'a', 'an', 'the', 'and', 'but', 'or', 'for', 'to', 'of',
            'in', 'on', 'at', 'by', 'with', 'about', 'please', 'thanks', 'hi',
            'hello', 'hey', 'ok', 'okay', 'yes', 'no', 'not', 'just', 'also'
        }
        
        # Tokenize and filter
        words = query.lower().replace('?', '').replace('.', '').replace(',', '').split()
        keywords = [w for w in words if w not in stop_words and len(w) > 2]
        
        return keywords[:5]  # Limit to top 5 keywords
    
    def get_memories_by_type(self, memory_type: str) -> List[Memory]:
        """Get all memories of a specific type."""
        return self.store.get_by_type(memory_type)
    
    def get_recent_memories(self, n: int = 10) -> List[Memory]:
        """Get the N most recently created memories."""
        all_memories = self.store.get_all()
        sorted_memories = sorted(all_memories, key=lambda m: m.created_at, reverse=True)
        return sorted_memories[:n]
    
    def get_most_used_memories(self, n: int = 10) -> List[Memory]:
        """Get the N most frequently accessed memories."""
        all_memories = self.store.get_all()
        sorted_memories = sorted(all_memories, key=lambda m: m.access_count, reverse=True)
        return sorted_memories[:n]
