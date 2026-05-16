"""Tests for quality metrics and report generator."""

import os
import json
import tempfile
import pytest
from llm_eval.metrics.quality_metrics import QualityMetrics
from llm_eval.metrics.report_generator import ReportGenerator


class TestQualityMetrics:
    def setup_method(self):
        self.metrics = QualityMetrics()

    def test_compute_overall(self):
        dimensions = {
            "semantic_accuracy": {"mean_score": 0.85, "pass_rate": 0.9},
            "hallucination_risk": {"mean_score": 0.90, "pass_rate": 0.95},
            "contextual_consistency": {"mean_score": 0.78, "pass_rate": 0.85},
            "memory_retention": {"mean_score": 0.72, "pass_rate": 0.80},
        }
        result = self.metrics.compute_overall(dimensions)
        assert "overall_score" in result
        assert 0.0 <= result["overall_score"] <= 1.0
        assert "pass" in result
        assert "dimension_scores" in result

    def test_compute_with_partial_dimensions(self):
        dimensions = {
            "semantic_accuracy": {"mean_score": 0.85, "pass_rate": 0.9},
        }
        result = self.metrics.compute_overall(dimensions)
        assert result["overall_score"] > 0

    def test_compare_runs(self):
        run_a = {"summary": {"overall_score": 0.75, "dimension_scores": {"semantic_accuracy": {"score": 0.80}}}}
        run_b = {"summary": {"overall_score": 0.82, "dimension_scores": {"semantic_accuracy": {"score": 0.88}}}}
        result = self.metrics.compare_runs(run_a, run_b)
        assert result["improved"] is True
        assert result["overall_delta"] > 0

    def test_empty_dimensions(self):
        result = self.metrics.compute_overall({})
        assert result["overall_score"] == 0.0


class TestReportGenerator:
    def setup_method(self):
        self.gen = ReportGenerator()
        self.sample_results = {
            "run_id": "test-001",
            "timestamp": "2025-02-15T14:30:00Z",
            "summary": {
                "overall_score": 0.82,
                "pass": True,
                "total_samples": 50,
                "evaluation_time_seconds": 5.2,
            },
            "dimensions": {
                "semantic_accuracy": {"mean_score": 0.87, "pass_rate": 0.9},
                "hallucination_risk": {"mean_score": 0.91, "pass_rate": 0.95},
            },
            "preprocessing": {"total_input": 55, "total_processed": 50, "total_skipped": 5},
        }

    def test_json_report(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            self.gen.to_json(self.sample_results, f.name)
            with open(f.name) as rf:
                loaded = json.load(rf)
                assert loaded["run_id"] == "test-001"
        os.unlink(f.name)

    def test_markdown_report(self):
        with tempfile.NamedTemporaryFile(suffix=".md", delete=False, mode="w") as f:
            self.gen.to_markdown(self.sample_results, f.name)
            with open(f.name) as rf:
                content = rf.read()
                assert "# LLM Evaluation Report" in content
                assert "test-001" in content
                assert "Semantic Accuracy" in content
        os.unlink(f.name)
