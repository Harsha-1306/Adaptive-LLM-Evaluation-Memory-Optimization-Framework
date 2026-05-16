"""Tests for semantic accuracy evaluator."""

import pytest
from llm_eval.evaluators.semantic_accuracy import SemanticAccuracyEvaluator


class TestSemanticAccuracyEvaluator:
    def setup_method(self):
        self.evaluator = SemanticAccuracyEvaluator(similarity_threshold=0.5)

    def test_identical_texts(self):
        result = self.evaluator.evaluate("Hello world", "Hello world")
        assert result["score"] >= 0.9
        assert result["pass"] is True

    def test_similar_texts(self):
        result = self.evaluator.evaluate(
            "Python is a programming language",
            "Python is a coding language for developers",
        )
        assert 0.0 < result["score"] <= 1.0
        assert "breakdown" in result

    def test_dissimilar_texts(self):
        result = self.evaluator.evaluate(
            "The weather is sunny today",
            "Quantum mechanics describes subatomic particles",
        )
        assert result["score"] < 0.5

    def test_empty_text(self):
        result = self.evaluator.evaluate("", "Some text")
        assert result["score"] == 0.0

    def test_batch_evaluation(self, sample_qa_pairs):
        result = self.evaluator.evaluate_batch(sample_qa_pairs)
        assert "mean_score" in result
        assert "pass_rate" in result
        assert result["total_samples"] == len(sample_qa_pairs)
        assert 0.0 <= result["mean_score"] <= 1.0

    def test_ngram_overlap(self):
        score = self.evaluator._ngram_overlap(
            "the cat sat on the mat", "the cat on the mat", n=2
        )
        assert 0.0 <= score <= 1.0

    def test_token_recall(self):
        score = self.evaluator._token_recall(
            "machine learning is great", "machine learning works well"
        )
        assert score == 0.5  # 2 out of 4 tokens overlap

    def test_threshold_pass_fail(self):
        high_eval = SemanticAccuracyEvaluator(similarity_threshold=0.99)
        result = high_eval.evaluate("cat", "cat dog")
        assert result["pass"] is False or result["score"] >= 0.99
