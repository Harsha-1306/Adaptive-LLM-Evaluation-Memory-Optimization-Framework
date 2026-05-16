"""Tests for evaluation runner (end-to-end)."""

import os
import json
import tempfile
import pytest
from llm_eval.pipeline.evaluation_runner import EvaluationRunner


class TestEvaluationRunner:
    def test_run_with_default_config(self):
        runner = EvaluationRunner()
        results = runner.run_evaluation("datasets/sample_conversations.json")
        assert "run_id" in results
        assert "summary" in results
        assert "dimensions" in results
        assert results["summary"]["total_samples"] > 0

    def test_run_with_yaml_config(self):
        runner = EvaluationRunner(config_path="configs/eval_config.yaml")
        results = runner.run_evaluation("datasets/sample_conversations.json")
        assert results["summary"]["overall_score"] >= 0

    def test_run_with_dict_config(self, config):
        runner = EvaluationRunner(config=config)
        results = runner.run_evaluation("datasets/sample_conversations.json")
        assert "dimensions" in results

    def test_generate_json_report(self):
        runner = EvaluationRunner()
        results = runner.run_evaluation("datasets/sample_conversations.json")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            runner.generate_report(results, f.name, fmt="json")
            assert os.path.getsize(f.name) > 0
            with open(f.name) as rf:
                loaded = json.load(rf)
                assert "summary" in loaded
        os.unlink(f.name)

    def test_generate_markdown_report(self):
        runner = EvaluationRunner()
        results = runner.run_evaluation("datasets/sample_conversations.json")
        with tempfile.NamedTemporaryFile(suffix=".md", delete=False, mode="w") as f:
            runner.generate_report(results, f.name, fmt="markdown")
            assert os.path.getsize(f.name) > 0
        os.unlink(f.name)

    def test_preprocessing_stats(self):
        runner = EvaluationRunner()
        results = runner.run_evaluation("datasets/sample_conversations.json")
        assert "preprocessing" in results
        assert results["preprocessing"]["total_input"] > 0
