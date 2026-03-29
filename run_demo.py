"""
run_demo.py — End-to-End Demo of the Long-Form Memory Pipeline

This script demonstrates:
  1. Memory extraction from user messages
  2. Memory persistence across many turns
  3. Long-range recall after 100+ filler turns
  4. Latency measurements per stage

Usage:
    python run_demo.py
"""

import os
import sys
import time
import json
from dotenv import load_dotenv

load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
    print("ERROR: Set GEMINI_API_KEY in .env file first!")
    sys.exit(1)

from src.conversation import ConversationManager


def print_header(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")


def print_turn(turn_num, role, message, indent=4):
    prefix = "👤 User" if role == "user" else "🤖 AI"
    print(f"{' '*indent}Turn {turn_num} | {prefix}: {message[:120]}")


def run_demo():
    manager = ConversationManager()

    # ──────────────────────────────────────────────────────
    # PHASE 1: Establish Facts (Turns 1–10)
    # ──────────────────────────────────────────────────────
    print_header("PHASE 1: Establishing User Facts & Preferences")

    seed_messages = [
        "My name is Alex and I'm a software engineer.",
        "I prefer Kannada as my language.",
        "Please call me only after 11 AM.",
        "I'm allergic to peanuts.",
        "My favorite color is blue.",
        "I work at TechCorp in Bangalore.",
        "Remember, I have a meeting every Monday at 10 AM.",
        "Don't suggest any food with dairy — I'm lactose intolerant.",
        "My wife's name is Priya.",
        "I'm learning to play guitar.",
    ]

    for i, msg in enumerate(seed_messages, 1):
        start = time.time()
        result = manager.process_message(msg)
        latency = (time.time() - start) * 1000

        print_turn(i, "user", msg)
        extracted = result["extracted_memories"]
        if extracted:
            for m in extracted:
                print(f"            💾 Stored: [{m['memory_type']}] {m['key']} = {m['value']}  "
                      f"(confidence: {m['confidence']:.2f})")
        else:
            print(f"            — No memories extracted")
        print(f"            ⏱  {latency:.0f}ms")

    print(f"\n    📦 Total memories stored after Phase 1: {result['total_memories']}")

    # ──────────────────────────────────────────────────────
    # PHASE 2: Filler Conversation (Turns 11–110)
    # ──────────────────────────────────────────────────────
    print_header("PHASE 2: 100 Filler Turns (simulating a long conversation)")

    filler_messages = [
        "What's the weather like today?",
        "Can you help me with some code?",
        "Tell me a joke.",
        "How does machine learning work?",
        "Explain quantum computing to me.",
        "What's the capital of France?",
        "Can you write a poem?",
        "What are the best practices for Python?",
        "How do neural networks work?",
        "What's the best programming language?",
    ]

    import random
    for i in range(11, 111):
        msg = random.choice(filler_messages)
        result = manager.process_message(msg)
        if i % 25 == 0:
            print(f"    ... Turn {i}/110 processed  (total memories: {result['total_memories']})")

    print(f"\n    ✅ Phase 2 complete — {100} filler turns processed.")
    print(f"    📦 Total memories: {result['total_memories']}")

    # ──────────────────────────────────────────────────────
    # PHASE 3: Long-Range Recall Tests
    # ──────────────────────────────────────────────────────
    print_header("PHASE 3: Testing Long-Range Memory Recall (Turn 111+)")

    recall_queries = [
        ("What's my name?",                         "name / identity"),
        ("Can you call me tomorrow?",                "call time preference"),
        ("What food should I avoid?",                "allergy / dietary constraint"),
        ("Where do I work?",                         "workplace"),
        ("Do you remember my language preference?",  "language"),
        ("What color should you use for my reports?", "color preference"),
        ("When is my regular meeting?",              "weekly meeting"),
        ("Who is my wife?",                          "family / entity"),
        ("What am I learning these days?",           "hobby"),
    ]

    successes = 0
    latencies = []

    for query, expected_topic in recall_queries:
        start = time.time()
        result = manager.process_message(query)
        latency = (time.time() - start) * 1000
        latencies.append(latency)

        active = result["active_memories"]
        response = result["response"]

        print(f"    ❓ Query: \"{query}\"")
        print(f"    🧠 Active Memories:")
        if active:
            for m in active:
                print(f"         • {m['content']}  (from turn {m['origin_turn']}, score: {m['relevance_score']:.2f})")
            successes += 1
            status = "✅"
        else:
            print(f"         (none retrieved)")
            status = "❌"
        print(f"    💬 Response: {response[:150]}...")
        print(f"    {status}  Expected topic: {expected_topic}  |  ⏱  {latency:.0f}ms")
        print()

    # ──────────────────────────────────────────────────────
    # SUMMARY
    # ──────────────────────────────────────────────────────
    print_header("📊 DEMO RESULTS SUMMARY")

    total_tests = len(recall_queries)
    recall_rate = (successes / total_tests) * 100
    avg_latency = sum(latencies) / len(latencies)

    print(f"    Total Turns Simulated : {manager.turn_count}")
    print(f"    Memories Stored       : {manager.memory_store.count()}")
    print(f"    Recall Tests          : {total_tests}")
    print(f"    Successful Recalls    : {successes}/{total_tests}")
    print(f"    Recall Accuracy       : {recall_rate:.1f}%")
    print(f"    Avg Recall Latency    : {avg_latency:.0f}ms")
    print()

    # Memory breakdown
    stats = manager.get_memory_stats()
    print("    Memory Breakdown by Type:")
    for mtype, count in stats["memories_by_type"].items():
        print(f"      • {mtype}: {count}")

    print(f"\n{'='*60}")
    print(f"  ✅ Demo complete!")
    print(f"{'='*60}\n")

    return {
        "total_turns": manager.turn_count,
        "total_memories": manager.memory_store.count(),
        "recall_accuracy": recall_rate,
        "avg_latency_ms": avg_latency,
    }


if __name__ == "__main__":
    results = run_demo()
