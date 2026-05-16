"""Tests for latency profiler."""

import time
import pytest
from llm_eval.evaluators.latency_profiler import LatencyProfiler


class TestLatencyProfiler:
    def setup_method(self):
        self.profiler = LatencyProfiler(max_acceptable_ms=5000)

    def test_profile_function(self):
        def fast_func():
            return sum(range(1000))

        result = self.profiler.profile(fast_func, iterations=5)
        assert result["total_measurements"] == 5
        assert result["mean_ms"] >= 0
        assert result["pass"] is True
        assert "percentiles" in result

    def test_evaluate_latencies(self):
        latencies = [100.0, 150.0, 200.0, 250.0, 300.0]
        result = self.profiler.evaluate_latencies(latencies)
        assert result["mean_ms"] == 200.0
        assert result["min_ms"] == 100.0
        assert result["max_ms"] == 300.0

    def test_throughput_benchmark(self):
        def process(x):
            return x * 2

        inputs = list(range(20))
        result = self.profiler.benchmark_throughput(process, inputs)
        assert "throughput" in result
        assert result["throughput"]["total_inputs"] == 20
        assert result["throughput"]["inputs_per_second"] > 0

    def test_pass_fail_threshold(self):
        strict = LatencyProfiler(max_acceptable_ms=0.001)
        def slow_func():
            time.sleep(0.01)
        result = strict.profile(slow_func, iterations=2)
        assert result["pass"] is False

    def test_percentile_computation(self):
        latencies = list(range(1, 101))  # 1 to 100
        result = self.profiler.evaluate_latencies(latencies)
        assert result["percentiles"]["p50_ms"] == 50.5
        assert result["percentiles"]["p99_ms"] >= 99.0
