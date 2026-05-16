"""Tests for memory optimizer."""

import pytest
from llm_eval.memory.memory_optimizer import MemoryOptimizer
from llm_eval.memory.conversation_memory import ConversationMemory


class TestMemoryOptimizer:
    def setup_method(self):
        self.optimizer = MemoryOptimizer(max_tokens=200)

    def test_sliding_window_within_budget(self):
        turns = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]
        result = self.optimizer.optimize(turns)
        assert result["strategy"] == "sliding_window"
        assert len(result["turns"]) == 2
        assert result["tokens_removed"] == 0

    def test_sliding_window_over_budget(self):
        turns = [{"role": "user", "content": "x " * 200} for _ in range(10)]
        result = self.optimizer.optimize(turns)
        assert result["tokens_removed"] > 0
        assert len(result["turns"]) < 10

    def test_importance_weighted(self):
        opt = MemoryOptimizer(max_tokens=100, strategy="importance_weighted")
        turns = [
            {"role": "user", "content": "What is Python?"},
            {"role": "assistant", "content": "Python is a programming language."},
            {"role": "user", "content": "Tell me more details about its features?"},
            {"role": "assistant", "content": "It supports OOP, FP, and has a large ecosystem."},
        ]
        result = opt.optimize(turns)
        assert result["strategy"] == "importance_weighted"

    def test_recency_biased(self):
        opt = MemoryOptimizer(max_tokens=50, strategy="recency_biased")
        turns = [{"role": "user", "content": f"Message {i} " * 20} for i in range(10)]
        result = opt.optimize(turns)
        assert result["strategy"] == "recency_biased"
        # Should keep recent turns
        assert len(result["turns"]) > 0

    def test_token_estimation(self):
        tokens = self.optimizer.estimate_tokens("Hello world this is a test")
        assert tokens > 0

    def test_conversation_memory_integration(self):
        memory = ConversationMemory(max_turns=50)
        for i in range(20):
            memory.add_turn("user", f"Question {i} about topic")
            memory.add_turn("assistant", f"Answer {i} with details")

        turns = memory.get_full_history()
        result = self.optimizer.optimize(turns)
        assert len(result["turns"]) <= len(turns)


class TestConversationMemory:
    def test_add_and_retrieve(self):
        mem = ConversationMemory()
        mem.add_turn("user", "Hello")
        mem.add_turn("assistant", "Hi there")
        assert len(mem.get_full_history()) == 2

    def test_recent_retrieval(self):
        mem = ConversationMemory()
        for i in range(20):
            mem.add_turn("user", f"Message {i}")
        recent = mem.get_recent(5)
        assert len(recent) == 5

    def test_search(self):
        mem = ConversationMemory()
        mem.add_turn("user", "Tell me about Python programming")
        mem.add_turn("assistant", "Python is a great language")
        mem.add_turn("user", "What about JavaScript?")
        results = mem.search("Python", top_k=2)
        assert len(results) > 0

    def test_key_facts(self):
        mem = ConversationMemory()
        mem.add_key_fact("Paris is the capital of France")
        mem.add_key_fact("Paris is the capital of France")  # Duplicate
        assert len(mem.key_facts) == 1

    def test_stats(self):
        mem = ConversationMemory()
        mem.add_turn("user", "Hello")
        mem.add_turn("assistant", "Hi")
        stats = mem.get_stats()
        assert stats["total_turns"] == 2
        assert stats["user_turns"] == 1
        assert stats["assistant_turns"] == 1

    def test_clear(self):
        mem = ConversationMemory()
        mem.add_turn("user", "Hello")
        mem.clear()
        assert len(mem.get_full_history()) == 0

    def test_max_turns_limit(self):
        mem = ConversationMemory(max_turns=5)
        for i in range(10):
            mem.add_turn("user", f"Turn {i}")
        assert len(mem.turns) == 5
