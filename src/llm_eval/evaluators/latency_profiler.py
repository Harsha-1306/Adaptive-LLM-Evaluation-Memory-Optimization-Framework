"""Response latency profiling and throughput benchmarking."""

import time
import numpy as np
from typing import Callable, Any


class LatencyProfiler:
    """Profiles response latency and computes throughput metrics."""

    def __init__(self, max_acceptable_ms: float = 2000.0, percentiles: list = None):
        self.max_acceptable_ms = max_acceptable_ms
        self.percentiles = percentiles or [50, 95, 99]

    def profile(self, func: Callable, *args, iterations: int = 10, **kwargs) -> dict:
        """Profile a callable's execution time over multiple iterations."""
        latencies_ms = []

        for _ in range(iterations):
            start = time.perf_counter()
            func(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies_ms.append(elapsed_ms)

        return self._compute_stats(latencies_ms)

    def evaluate_latencies(self, latencies_ms: list[float]) -> dict:
        """Evaluate a list of pre-recorded latency measurements."""
        return self._compute_stats(latencies_ms)

    def benchmark_throughput(
        self, func: Callable, inputs: list[Any], **kwargs
    ) -> dict:
        """Benchmark throughput by processing a list of inputs."""
        latencies_ms = []

        total_start = time.perf_counter()
        for inp in inputs:
            start = time.perf_counter()
            func(inp, **kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies_ms.append(elapsed_ms)
        total_elapsed = time.perf_counter() - total_start

        stats = self._compute_stats(latencies_ms)
        stats["throughput"] = {
            "total_inputs": len(inputs),
            "total_time_seconds": round(total_elapsed, 4),
            "inputs_per_second": round(len(inputs) / total_elapsed, 2) if total_elapsed > 0 else 0,
        }
        return stats

    def _compute_stats(self, latencies_ms: list[float]) -> dict:
        """Compute statistical summary of latency measurements."""
        arr = np.array(latencies_ms, dtype=np.float64)

        percentile_results = {}
        for p in self.percentiles:
            percentile_results[f"p{p}_ms"] = round(float(np.percentile(arr, p)), 2)

        mean_ms = float(np.mean(arr))
        max_ms = float(np.max(arr))

        return {
            "mean_ms": round(mean_ms, 2),
            "median_ms": round(float(np.median(arr)), 2),
            "std_ms": round(float(np.std(arr)), 2),
            "min_ms": round(float(np.min(arr)), 2),
            "max_ms": round(max_ms, 2),
            "percentiles": percentile_results,
            "total_measurements": len(latencies_ms),
            "pass": max_ms <= self.max_acceptable_ms,
            "threshold_ms": self.max_acceptable_ms,
        }
