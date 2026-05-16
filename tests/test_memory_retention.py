"""Tests for memory retention evaluator."""

import pytest
from llm_eval.evaluators.memory_retention import MemoryRetentionEvaluator


class TestMemoryRetentionEvaluator:
    def setup_method(self):
        self.evaluator = MemoryRetentionEvaluator(min_recall_score=0.5)

    def test_good_retention(self, sample_conversation, sample_key_facts):
        result = self.evaluator.evaluate(sample_conversation, sample_key_facts)
        assert result["score"] > 0
        assert result["num_key_facts"] == len(sample_key_facts)
        assert result["num_turns"] == len(sample_conversation)

    def test_empty_facts(self, sample_conversation):
        result = self.evaluator.evaluate(sample_conversation, [])
        assert result["score"] == 1.0
        assert result["pass"] is True

    def test_empty_conversation(self, sample_key_facts):
        result = self.evaluator.evaluate([], sample_key_facts)
        assert result["score"] == 1.0

    def test_fact_recall(self, sample_conversation, sample_key_facts):
        score = self.evaluator._fact_recall_score(sample_conversation, sample_key_facts)
        assert 0.0 <= score <= 1.0

    def test_batch_evaluation(self, sample_conversation, sample_key_facts):
        samples = [
            {"conversation": sample_conversation, "key_facts": sample_key_facts},
            {"conversation": sample_conversation[:2], "key_facts": sample_key_facts[:1]},
        ]
        result = self.evaluator.evaluate_batch(samples)
        assert result["total_samples"] == 2
        assert "mean_score" in result
        assert "pass_rate" in result

    def test_no_recall(self):
        conv = [
            {"role": "user", "content": "Tell me a joke"},
            {"role": "assistant", "content": "Why did the chicken cross the road?"},
        ]
        facts = ["quantum computing uses qubits", "neural networks have layers"]
        result = self.evaluator.evaluate(conv, facts)
        assert result["score"] < 0.5
