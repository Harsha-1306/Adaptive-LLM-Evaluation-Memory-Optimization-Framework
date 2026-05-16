"""Tests for contextual consistency evaluator."""

import pytest
from llm_eval.evaluators.contextual_consistency import ContextualConsistencyEvaluator


class TestContextualConsistencyEvaluator:
    def setup_method(self):
        self.evaluator = ContextualConsistencyEvaluator(window_size=5)

    def test_consistent_conversation(self, sample_conversation):
        result = self.evaluator.evaluate(sample_conversation)
        assert result["score"] > 0
        assert "breakdown" in result
        assert result["num_turns"] == len(sample_conversation)

    def test_single_turn(self):
        result = self.evaluator.evaluate([{"role": "user", "content": "Hello"}])
        assert result["score"] == 1.0
        assert result["pass"] is True

    def test_empty_conversation(self):
        result = self.evaluator.evaluate([])
        assert result["score"] == 1.0

    def test_topic_coherence(self, sample_conversation):
        score = self.evaluator._topic_coherence(sample_conversation)
        assert 0.0 <= score <= 1.0

    def test_response_relevance(self, sample_conversation):
        score = self.evaluator._response_relevance(sample_conversation)
        assert 0.0 <= score <= 1.0

    def test_batch_evaluation(self, sample_conversation):
        conversations = [sample_conversation, sample_conversation[:2]]
        result = self.evaluator.evaluate_batch(conversations)
        assert result["total_conversations"] == 2
        assert "mean_score" in result

    def test_incoherent_conversation(self):
        conv = [
            {"role": "user", "content": "Tell me about quantum physics and wave functions."},
            {"role": "assistant", "content": "I love cooking pasta with tomato sauce and basil leaves."},
            {"role": "user", "content": "What about string theory and dimensions?"},
            {"role": "assistant", "content": "The best vacation spots include beaches and mountains."},
        ]
        result = self.evaluator.evaluate(conv)
        # Incoherent should score lower
        assert result["score"] < 0.9
