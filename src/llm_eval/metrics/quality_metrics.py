"""Aggregated quality metrics computation."""

import numpy as np


class QualityMetrics:
    """Computes overall quality metrics from evaluation dimensions."""

    DIMENSION_WEIGHTS = {
        "semantic_accuracy": 0.30,
        "hallucination_risk": 0.25,
        "contextual_consistency": 0.25,
        "memory_retention": 0.20,
    }

    def compute_overall(self, dimensions: dict) -> dict:
        """Compute weighted overall score from dimension results."""
        scores = {}
        weighted_sum = 0.0
        total_weight = 0.0

        for dim, weight in self.DIMENSION_WEIGHTS.items():
            if dim in dimensions and "mean_score" in dimensions[dim]:
                score = dimensions[dim]["mean_score"]
                scores[dim] = {"score": score, "weight": weight, "weighted": round(score * weight, 4)}
                weighted_sum += score * weight
                total_weight += weight
            elif dim in dimensions and "score" in dimensions[dim]:
                score = dimensions[dim]["score"]
                scores[dim] = {"score": score, "weight": weight, "weighted": round(score * weight, 4)}
                weighted_sum += score * weight
                total_weight += weight

        overall = weighted_sum / total_weight if total_weight > 0 else 0.0

        pass_rates = []
        for dim in dimensions:
            if "pass_rate" in dimensions[dim]:
                pass_rates.append(dimensions[dim]["pass_rate"])

        return {
            "overall_score": round(overall, 4),
            "pass": overall >= 0.70,
            "dimension_scores": scores,
            "average_pass_rate": round(float(np.mean(pass_rates)), 4) if pass_rates else None,
        }

    def compare_runs(self, run_a: dict, run_b: dict) -> dict:
        """Compare two evaluation runs and compute deltas."""
        summary_a = run_a.get("summary", {})
        summary_b = run_b.get("summary", {})

        score_a = summary_a.get("overall_score", 0)
        score_b = summary_b.get("overall_score", 0)

        dimension_deltas = {}
        dims_a = summary_a.get("dimension_scores", {})
        dims_b = summary_b.get("dimension_scores", {})

        all_dims = set(dims_a.keys()) | set(dims_b.keys())
        for dim in all_dims:
            s_a = dims_a.get(dim, {}).get("score", 0)
            s_b = dims_b.get(dim, {}).get("score", 0)
            dimension_deltas[dim] = {
                "run_a": round(s_a, 4),
                "run_b": round(s_b, 4),
                "delta": round(s_b - s_a, 4),
                "improved": s_b > s_a,
            }

        return {
            "overall_delta": round(score_b - score_a, 4),
            "improved": score_b > score_a,
            "run_a_score": round(score_a, 4),
            "run_b_score": round(score_b, 4),
            "dimension_deltas": dimension_deltas,
        }
