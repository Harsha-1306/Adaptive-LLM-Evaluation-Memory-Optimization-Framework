"""Tests for dataset validation."""

import pytest
from llm_eval.pipeline.validation import DatasetValidator


class TestDatasetValidator:
    def setup_method(self):
        self.validator = DatasetValidator(strict=False)

    def test_valid_qa_dataset(self):
        samples = [
            {"expected": "Hello", "generated": "Hi there"},
            {"expected": "World", "generated": "Globe"},
        ]
        result = self.validator.validate(samples, "qa_pair")
        assert result["valid"] is True
        assert result["error_count"] == 0

    def test_missing_fields(self):
        samples = [{"expected": "Hello"}]  # Missing 'generated'
        result = self.validator.validate(samples, "qa_pair")
        assert result["error_count"] > 0

    def test_empty_dataset(self):
        result = self.validator.validate([], "qa_pair")
        assert result["valid"] is False

    def test_conversation_validation(self):
        samples = [
            {"conversation": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
            ]}
        ]
        result = self.validator.validate(samples, "conversation")
        assert result["valid"] is True

    def test_invalid_turn_structure(self):
        validator = DatasetValidator(strict=True)
        samples = [
            {"conversation": [
                {"role": "user"},  # Missing content
            ]}
        ]
        result = validator.validate(samples, "conversation")
        assert result["error_count"] > 0

    def test_validate_file(self):
        result = self.validator.validate_file("datasets/sample_conversations.json")
        assert result["total_samples"] > 0

    def test_validate_nonexistent_file(self):
        result = self.validator.validate_file("nonexistent.json")
        assert result["valid"] is False
