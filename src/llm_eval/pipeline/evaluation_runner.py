"""Orchestrates full evaluation runs across all dimensions."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from ..evaluators import (
    SemanticAccuracyEvaluator,
    HallucinationDetector,
    ContextualConsistencyEvaluator,
    LatencyProfiler,
    MemoryRetentionEvaluator,
)
from .dataset_preprocessor import DatasetPreprocessor
from .validation import DatasetValidator
from ..metrics.quality_metrics import QualityMetrics
from ..metrics.report_generator import ReportGenerator


class EvaluationRunner:
    """Orchestrates end-to-end evaluation pipeline."""

    def __init__(self, config_path: str = None, config: dict = None):
        self.config = config or self._load_config(config_path)
        self._init_evaluators()
        self.preprocessor = DatasetPreprocessor()
        self.validator = DatasetValidator()
        self.metrics = QualityMetrics()
        self.report_gen = ReportGenerator()

    def run_evaluation(self, dataset_path: str) -> dict:
        """Run full evaluation pipeline on a dataset."""
        run_id = f"eval-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
        start_time = time.time()

        # Load and preprocess
        raw_data = self.preprocessor.load_dataset(dataset_path)
        processed = self.preprocessor.preprocess(raw_data)
        samples = processed["samples"]

        results = {"run_id": run_id, "timestamp": datetime.now(timezone.utc).isoformat()}
        results["preprocessing"] = {
            "total_input": processed["total_input"],
            "total_processed": processed["total_processed"],
            "total_skipped": processed["total_skipped"],
        }

        # Run evaluations based on available data
        dimensions = {}

        # Semantic accuracy (qa_pair samples)
        qa_pairs = [(s["expected"], s["generated"]) for s in samples
                     if "expected" in s and "generated" in s]
        if qa_pairs:
            dimensions["semantic_accuracy"] = self.semantic_eval.evaluate_batch(qa_pairs)

        # Hallucination detection
        hall_samples = [s for s in samples if "response" in s and "source_context" in s]
        if hall_samples:
            dimensions["hallucination_risk"] = self.hallucination_eval.evaluate_batch(hall_samples)

        # Contextual consistency
        conv_samples = [s["conversation"] for s in samples if "conversation" in s]
        if conv_samples:
            dimensions["contextual_consistency"] = self.consistency_eval.evaluate_batch(conv_samples)

        # Memory retention
        mem_samples = [s for s in samples if "conversation" in s and "key_facts" in s]
        if mem_samples:
            dimensions["memory_retention"] = self.memory_eval.evaluate_batch(mem_samples)

        # Latency (simulate with evaluation processing time)
        elapsed = time.time() - start_time
        dimensions["evaluation_metadata"] = {
            "total_time_seconds": round(elapsed, 4),
            "samples_per_second": round(len(samples) / elapsed, 2) if elapsed > 0 else 0,
        }

        results["dimensions"] = dimensions

        # Compute overall metrics
        results["summary"] = self.metrics.compute_overall(dimensions)
        results["summary"]["total_samples"] = len(samples)
        results["summary"]["evaluation_time_seconds"] = round(elapsed, 4)

        return results

    def generate_report(self, results: dict, output_path: str, fmt: str = "json"):
        """Generate evaluation report."""
        if fmt == "json":
            self.report_gen.to_json(results, output_path)
        elif fmt == "markdown":
            self.report_gen.to_markdown(results, output_path)
        else:
            self.report_gen.to_json(results, output_path)

    def _load_config(self, path: str = None) -> dict:
        """Load YAML configuration."""
        if path and Path(path).exists():
            with open(path, "r") as f:
                return yaml.safe_load(f)
        return self._default_config()

    def _default_config(self) -> dict:
        return {
            "evaluation": {
                "semantic_accuracy": {"similarity_threshold": 0.75, "method": "tfidf_cosine"},
                "hallucination": {"confidence_threshold": 0.6, "check_entities": True},
                "consistency": {"window_size": 5, "contradiction_threshold": 0.3},
                "latency": {"max_acceptable_ms": 2000, "percentiles": [50, 95, 99]},
                "memory_retention": {"decay_window": 10, "min_recall_score": 0.7},
            }
        }

    def _init_evaluators(self):
        ec = self.config.get("evaluation", {})
        sa = ec.get("semantic_accuracy", {})
        self.semantic_eval = SemanticAccuracyEvaluator(
            similarity_threshold=sa.get("similarity_threshold", 0.75),
            method=sa.get("method", "tfidf_cosine"),
        )
        hc = ec.get("hallucination", {})
        self.hallucination_eval = HallucinationDetector(
            confidence_threshold=hc.get("confidence_threshold", 0.6),
            check_entities=hc.get("check_entities", True),
        )
        cc = ec.get("consistency", {})
        self.consistency_eval = ContextualConsistencyEvaluator(
            window_size=cc.get("window_size", 5),
            contradiction_threshold=cc.get("contradiction_threshold", 0.3),
        )
        lc = ec.get("latency", {})
        self.latency_eval = LatencyProfiler(
            max_acceptable_ms=lc.get("max_acceptable_ms", 2000),
            percentiles=lc.get("percentiles", [50, 95, 99]),
        )
        mc = ec.get("memory_retention", {})
        self.memory_eval = MemoryRetentionEvaluator(
            decay_window=mc.get("decay_window", 10),
            min_recall_score=mc.get("min_recall_score", 0.7),
        )
