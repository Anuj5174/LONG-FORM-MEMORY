# Memory Extraction - Extract memories from conversation using Gemini
import json
import time
from typing import List, Optional
import google.generativeai as genai
from .config import GEMINI_API_KEY, EXTRACTION_MODEL, MEMORY_CONFIDENCE_THRESHOLD
from .models import Memory, MemoryExtractionResult


EXTRACTION_SYSTEM_PROMPT = """You are a memory extraction system. Your job is to identify important information from user messages that should be remembered for future reference.

Extract the following types of memories:
1. **preference** - User preferences (language, time, communication style, likes/dislikes)
2. **fact** - Factual information about the user (name, location, job, relationships)
3. **entity** - Important entities mentioned (people, places, organizations, products)
4. **commitment** - Promises, appointments, deadlines, or scheduled events
5. **instruction** - Explicit instructions on how the AI should behave
6. **constraint** - Limitations or restrictions the user has mentioned

For each memory, provide:
- type: one of the above categories
- key: a short identifier for what this memory is about
- value: the actual information to remember
- confidence: how confident you are this should be remembered (0.0 to 1.0)
- importance: how important this information is for future interactions (0.0 to 1.0)

IMPORTANT RULES:
- Only extract information that would be useful in future turns
- Do NOT extract greetings, small talk, or transient information
- Do NOT extract information that is only relevant to the current turn
- Be selective - not every message contains memorable information
- If nothing is worth remembering, return an empty list

Respond ONLY with valid JSON in this exact format:
{
    "memories": [
        {
            "type": "preference",
            "key": "language_preference",
            "value": "Kannada",
            "confidence": 0.95,
            "importance": 0.8
        }
    ],
    "reasoning": "Brief explanation of why you extracted these memories"
}

If no memories should be extracted, respond with:
{
    "memories": [],
    "reasoning": "No memorable information in this message"
}"""


def retry_with_backoff(func, max_retries=3, initial_delay=10):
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


class MemoryExtractor:
    """Extracts memorable information from conversation turns using Gemini."""
    
    def __init__(self, api_key: Optional[str] = None):
        genai.configure(api_key=api_key or GEMINI_API_KEY)
        self.model = genai.GenerativeModel(EXTRACTION_MODEL)
    
    async def extract_async(self, message: str, turn_number: int, context: str = "") -> MemoryExtractionResult:
        """Async version of extract - for future optimization."""
        return self.extract(message, turn_number, context)
    
    def extract(self, message: str, turn_number: int, context: str = "") -> MemoryExtractionResult:
        """
        Extract memories from a user message.
        
        Args:
            message: The user's message
            turn_number: Current turn number in the conversation
            context: Optional context from recent turns
            
        Returns:
            MemoryExtractionResult with extracted memories
        """
        user_prompt = f"""Turn {turn_number}
User Message: "{message}"
"""
        if context:
            user_prompt += f"\nRecent Context:\n{context}"
        
        def make_request():
            return self.model.generate_content(
                [
                    {"role": "user", "parts": [EXTRACTION_SYSTEM_PROMPT]},
                    {"role": "model", "parts": ["I understand. I will extract memories from user messages and respond only with valid JSON."]},
                    {"role": "user", "parts": [user_prompt]}
                ],
                generation_config=genai.GenerationConfig(
                    temperature=0.3,
                    response_mime_type="application/json"
                )
            )
        
        try:
            response = retry_with_backoff(make_request)
            raw_output = response.text
            
            # Try to parse JSON
            try:
                parsed = json.loads(raw_output)
            except json.JSONDecodeError:
                # Try to extract JSON from the response
                import re
                json_match = re.search(r'\{.*\}', raw_output, re.DOTALL)
                if json_match:
                    parsed = json.loads(json_match.group())
                else:
                    parsed = {"memories": []}
            
            memories = []
            for mem_data in parsed.get("memories", []):
                # Only keep memories above confidence threshold
                if mem_data.get("confidence", 0) >= MEMORY_CONFIDENCE_THRESHOLD:
                    memory = Memory(
                        memory_type=mem_data["type"],
                        key=mem_data["key"],
                        value=mem_data["value"],
                        confidence=mem_data["confidence"],
                        importance=mem_data.get("importance", 0.5),
                        source_turn=turn_number,
                        source_text=message
                    )
                    memories.append(memory)
            
            return MemoryExtractionResult(
                memories=memories,
                raw_extraction=raw_output
            )
            
        except Exception as e:
            print(f"Memory extraction error: {e}")
            return MemoryExtractionResult(memories=[], raw_extraction=str(e))
    
    def extract_batch(self, messages: List[tuple[str, int]]) -> List[MemoryExtractionResult]:
        """
        Extract memories from multiple messages.
        
        Args:
            messages: List of (message, turn_number) tuples
            
        Returns:
            List of MemoryExtractionResult
        """
        results = []
        for message, turn_number in messages:
            result = self.extract(message, turn_number)
            results.append(result)
        return results
