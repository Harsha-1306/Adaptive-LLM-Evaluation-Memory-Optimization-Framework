"""Tests for hallucination detector."""

import pytest
from llm_eval.evaluators.hallucination_detector import HallucinationDetector


class TestHallucinationDetector:
    def setup_method(self):
        self.detector = HallucinationDetector(confidence_threshold=0.4)

    def test_grounded_response(self, hallucination_sample):
        result = self.detector.evaluate(
            hallucination_sample["response"],
            hallucination_sample["source_context"],
            hallucination_sample["reference"],
        )
        assert result["score"] > 0
        assert "hallucination_risk" in result
        assert result["hallucination_risk"] == round(1.0 - result["score"], 4)

    def test_completely_hallucinated(self):
        result = self.detector.evaluate(
            "The moon is made of green cheese and aliens live there.",
            "The moon is a natural satellite of Earth with a rocky surface.",
        )
        assert result["score"] < 0.8

    def test_entity_grounding(self):
        score = self.detector._entity_grounding_score(
            "Google developed Kubernetes for container orchestration.",
            "Google is a technology company. Kubernetes is an orchestration system.",
        )
        assert score > 0.0

    def test_claim_overlap(self):
        score = self.detector._claim_overlap_score(
            "Python is popular. It supports OOP.",
            "Python is a popular programming language that supports object-oriented programming.",
        )
        assert score > 0.0

    def test_batch_evaluation(self):
        samples = [
            {
                "response": "FastAPI is a Python web framework.",
                "source_context": "FastAPI is a modern Python web framework for building APIs.",
            },
            {
                "response": "React was invented in 2020 by Microsoft.",
                "source_context": "React is a JavaScript library created by Facebook in 2013.",
            },
        ]
        result = self.detector.evaluate_batch(samples)
        assert result["total_samples"] == 2
        assert "mean_hallucination_risk" in result

    def test_novel_assertion_ratio(self):
        ratio = self.detector._novel_assertion_ratio(
            "cats are fluffy animals", "cats are fluffy animals"
        )
        assert ratio == 0.0  # No novel assertions
