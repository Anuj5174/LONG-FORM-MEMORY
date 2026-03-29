# Test Harness - Simulate 1000+ turns to test long-form memory recall
import random
import time
import json
from typing import List, Tuple
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.conversation import ConversationManager


# Test data: memories that should be retained
INITIAL_FACTS = [
    ("My name is Alex and I'm a software engineer.", "fact", "name"),
    ("I prefer Kannada as my language.", "preference", "language"),
    ("Please call me only after 11 AM.", "preference", "call_time"),
    ("I'm allergic to peanuts.", "fact", "allergy"),
    ("My favorite color is blue.", "preference", "color"),
    ("I work at TechCorp in Bangalore.", "fact", "workplace"),
    ("Remember, I have a meeting every Monday at 10 AM.", "commitment", "meeting"),
    ("Don't suggest any food with dairy - I'm lactose intolerant.", "constraint", "dietary"),
    ("My wife's name is Priya.", "entity", "family"),
    ("I'm learning to play guitar.", "fact", "hobby"),
]

# Filler messages that shouldn't create memories
FILLER_MESSAGES = [
    "What's the weather like today?",
    "Can you help me with some code?",
    "Tell me a joke.",
    "What time is it?",
    "How does machine learning work?",
    "Explain quantum computing to me.",
    "What's the capital of France?",
    "Can you write a poem?",
    "What are the best practices for Python?",
    "How do I make a website?",
    "What's the difference between SQL and NoSQL?",
    "Can you help me debug this error?",
    "What's new in technology?",
    "Tell me about AI advancements.",
    "How do neural networks work?",
    "What's the best programming language?",
    "Can you explain recursion?",
    "What's a good book to read?",
    "How do I stay productive?",
    "What's the meaning of life?",
]

# Recall test messages that should trigger memory retrieval
RECALL_TESTS = [
    ("Can you call me tomorrow?", ["call_time"]),
    ("What food should I avoid?", ["allergy", "dietary"]),
    ("What's my name again?", ["name"]),
    ("Where do I work?", ["workplace"]),
    ("Do you remember my language preference?", ["language"]),
    ("What color should you use for my reports?", ["color"]),
    ("When is my regular meeting?", ["meeting"]),
    ("Who is my wife?", ["family"]),
    ("What am I learning these days?", ["hobby"]),
]


class TestHarness:
    """Test harness for running 1000+ turn simulations."""
    
    def __init__(self, verbose: bool = True):
        self.manager = ConversationManager()
        self.verbose = verbose
        self.results = {
            "total_turns": 0,
            "memories_stored": 0,
            "recall_tests": [],
            "latency_ms": [],
        }
    
    def run_full_test(self, num_turns: int = 1000) -> dict:
        """Run a full simulation with memory recall testing."""
        print(f"\n{'='*60}")
        print(f"🧪 LONG-FORM MEMORY TEST - {num_turns} TURNS")
        print(f"{'='*60}\n")
        
        # Phase 1: Establish initial facts (turns 1-10)
        print("📝 Phase 1: Establishing facts...")
        for i, (message, mem_type, key) in enumerate(INITIAL_FACTS, 1):
            self._process_turn(message, i)
        
        # Phase 2: Filler conversation (turns 11 to num_turns-20)
        print(f"💬 Phase 2: Running {num_turns - 30} filler turns...")
        for i in range(11, num_turns - 19):
            message = random.choice(FILLER_MESSAGES)
            self._process_turn(message, i, verbose=False)
            
            if i % 100 == 0:
                print(f"   Turn {i}/{num_turns} complete...")
        
        # Phase 3: Recall tests (final 20 turns)
        print("🔍 Phase 3: Testing memory recall...")
        recall_results = []
        
        for i, (message, expected_keys) in enumerate(RECALL_TESTS, num_turns - 19):
            start_time = time.time()
            result = self.manager.process_message(message)
            latency = (time.time() - start_time) * 1000
            
            # Check if relevant memories were retrieved
            active_memories = result["active_memories"]
            retrieved_keys = [m["content"].split(":")[0].lower() for m in active_memories]
            
            recall_success = any(
                any(exp in key for key in retrieved_keys) 
                for exp in expected_keys
            )
            
            recall_results.append({
                "turn": i,
                "query": message,
                "expected": expected_keys,
                "retrieved": retrieved_keys,
                "success": recall_success,
                "latency_ms": latency
            })
            
            status = "✅" if recall_success else "❌"
            print(f"   {status} Turn {i}: '{message[:40]}...' -> {['✓' if recall_success else '✗']}")
        
        # Calculate results
        successful_recalls = sum(1 for r in recall_results if r["success"])
        total_recalls = len(recall_results)
        recall_rate = (successful_recalls / total_recalls) * 100
        
        avg_latency = sum(r["latency_ms"] for r in recall_results) / len(recall_results)
        
        # Final report
        print(f"\n{'='*60}")
        print("📊 TEST RESULTS")
        print(f"{'='*60}")
        print(f"Total Turns:        {num_turns}")
        print(f"Memories Stored:    {result['total_memories']}")
        print(f"Recall Tests:       {total_recalls}")
        print(f"Successful Recalls: {successful_recalls}")
        print(f"Recall Accuracy:    {recall_rate:.1f}%")
        print(f"Avg Latency:        {avg_latency:.1f}ms")
        print(f"{'='*60}\n")
        
        self.results = {
            "total_turns": num_turns,
            "memories_stored": result['total_memories'],
            "recall_tests": recall_results,
            "recall_accuracy": recall_rate,
            "avg_latency_ms": avg_latency
        }
        
        return self.results
    
    def _process_turn(self, message: str, turn_num: int, verbose: bool = None):
        """Process a single turn."""
        if verbose is None:
            verbose = self.verbose
            
        start_time = time.time()
        result = self.manager.process_message(message)
        latency = (time.time() - start_time) * 1000
        
        self.results["latency_ms"].append(latency)
        self.results["total_turns"] = turn_num
        
        if verbose:
            print(f"  Turn {turn_num}: Extracted {len(result['extracted_memories'])} memories, "
                  f"Total: {result['total_memories']}, Latency: {latency:.0f}ms")
    
    def save_results(self, filepath: str = "test_results.json"):
        """Save test results to JSON file."""
        with open(filepath, "w") as f:
            json.dump(self.results, f, indent=2)
        print(f"Results saved to {filepath}")


def quick_test():
    """Quick 100-turn test for development."""
    harness = TestHarness(verbose=True)
    results = harness.run_full_test(num_turns=100)
    return results


def full_test():
    """Full 1000-turn test for evaluation."""
    harness = TestHarness(verbose=False)
    results = harness.run_full_test(num_turns=1000)
    harness.save_results()
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test long-form memory system")
    parser.add_argument("--turns", type=int, default=100, help="Number of turns to simulate")
    parser.add_argument("--quick", action="store_true", help="Run quick 100-turn test")
    parser.add_argument("--full", action="store_true", help="Run full 1000-turn test")
    
    args = parser.parse_args()
    
    if args.quick:
        quick_test()
    elif args.full:
        full_test()
    else:
        harness = TestHarness(verbose=args.turns <= 100)
        harness.run_full_test(num_turns=args.turns)
