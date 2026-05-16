"""Tests for dataset preprocessor."""

import json
import os
import tempfile
import pytest
from llm_eval.pipeline.dataset_preprocessor import DatasetPreprocessor


class TestDatasetPreprocessor:
    def setup_method(self):
        self.preprocessor = DatasetPreprocessor()

    def test_load_dataset(self):
        data = self.preprocessor.load_dataset("datasets/sample_conversations.json")
        assert isinstance(data, list)
        assert len(data) > 0

    def test_preprocess_samples(self, sample_dataset):
        result = self.preprocessor.preprocess(sample_dataset)
        assert result["total_input"] == len(sample_dataset)
        assert result["total_processed"] > 0
        assert "samples" in result

    def test_clean_text_strips_html(self):
        text = self.preprocessor._clean_text("<p>Hello <b>world</b></p>")
        assert "<" not in text
        assert "Hello world" in text

    def test_clean_text_normalizes_whitespace(self):
        text = self.preprocessor._clean_text("  hello   world  ")
        assert text == "hello world"

    def test_preprocess_conversation(self):
        conv = [
            {"role": "user", "content": "  Hello there  "},
            {"role": "assistant", "content": "Hi! How can I help?"},
            {"content": "Missing role"},  # Should be skipped
        ]
        result = self.preprocessor.preprocess_conversation(conv)
        assert len(result) == 2
        assert result[0]["content"] == "Hello there"

    def test_save_and_load(self, sample_dataset):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            result = self.preprocessor.preprocess(sample_dataset)
            self.preprocessor.save_processed(result, f.name)
            loaded = self.preprocessor.load_dataset(f.name)
            assert len(loaded) > 0
        os.unlink(f.name)

    def test_length_validation(self):
        short_preprocessor = DatasetPreprocessor(min_length=100)
        result = short_preprocessor.preprocess([{"text": "short"}])
        assert result["total_skipped"] > 0
