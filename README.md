# Adaptive LLM Evaluation & Memory Optimization Framework

A scalable evaluation framework for benchmarking Large Language Models across semantic accuracy, hallucination risk, contextual consistency, response latency, and memory retention quality.

## Architecture

```
llm-eval-framework/
├── .github/workflows/ci.yml        # CI/CD pipeline (GitHub Actions)
├── src/llm_eval/
│   ├── evaluators/                  # Core evaluation modules
│   │   ├── semantic_accuracy.py     # Cosine similarity & embedding-based scoring
│   │   ├── hallucination_detector.py # Factual grounding & claim verification
│   │   ├── contextual_consistency.py # Cross-turn coherence analysis
│   │   ├── latency_profiler.py      # Response timing & throughput metrics
│   │   └── memory_retention.py      # Session memory recall scoring
│   ├── pipeline/                    # Evaluation pipelines
│   │   ├── dataset_preprocessor.py  # Data cleaning, validation, tokenization
│   │   ├── validation.py           # Schema & format validation
│   │   └── evaluation_runner.py    # Orchestrates full evaluation runs
│   ├── memory/                     # Memory management
│   │   ├── conversation_memory.py  # Multi-turn conversation state
│   │   └── memory_optimizer.py     # Sliding window & summarization strategies
│   ├── metrics/                    # Metrics & reporting
│   │   ├── quality_metrics.py      # Aggregated quality scores
│   │   └── report_generator.py     # JSON/Markdown report generation
│   └── utils/                      # Utilities
│       ├── embeddings.py           # Vector embedding operations
│       └── tokenizer.py           # Text tokenization helpers
├── tests/                          # PyTest test suite (95%+ coverage)
├── datasets/                       # Sample evaluation datasets
├── configs/                        # YAML configuration
└── reports/                        # Generated evaluation reports
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11+ |
| Testing | PyTest, pytest-cov, pytest-asyncio |
| CI/CD | GitHub Actions |
| Numerical | NumPy, SciPy |
| NLP | scikit-learn (TF-IDF), NLTK (tokenization) |
| Config | PyYAML |
| Reports | JSON, Markdown |

## Key Features

### Evaluation Dimensions
- **Semantic Accuracy** — Embedding cosine similarity between expected and generated responses, TF-IDF overlap scoring, and n-gram precision/recall
- **Hallucination Detection** — Named entity grounding verification, claim extraction against source context, and unsupported assertion flagging
- **Contextual Consistency** — Cross-turn coherence scoring, entity tracking across conversation, contradiction detection
- **Response Latency** — Execution time profiling, throughput benchmarking, statistical latency distribution (p50/p95/p99)
- **Memory Retention** — Key fact recall across multi-turn sessions, temporal decay analysis, retrieval precision scoring

### Pipeline Features
- Automated dataset preprocessing with schema validation
- Configurable evaluation runs via YAML
- Parallel evaluation across multiple model outputs
- Structured JSON metrics export
- Markdown report generation with pass/fail thresholds

### CI/CD Integration
- GitHub Actions workflow with matrix testing (Python 3.11, 3.12)
- Automated test coverage enforcement (minimum 90%)
- Validation checks on evaluation datasets
- Reproducible evaluation runs on every push/PR

## Quick Start

### Installation

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Run Evaluation

```python
from llm_eval.pipeline.evaluation_runner import EvaluationRunner

runner = EvaluationRunner(config_path="configs/eval_config.yaml")
results = runner.run_evaluation("datasets/sample_conversations.json")
runner.generate_report(results, output_path="reports/eval_report.json")
```

### Run Tests

```bash
# Full test suite with coverage
pytest --cov=src/llm_eval --cov-report=term-missing -v

# Specific test module
pytest tests/test_semantic_accuracy.py -v

# With HTML coverage report
pytest --cov=src/llm_eval --cov-report=html
```

### Configuration

Edit `configs/eval_config.yaml`:

```yaml
evaluation:
  semantic_accuracy:
    similarity_threshold: 0.75
    method: "tfidf_cosine"
  hallucination:
    confidence_threshold: 0.6
    check_entities: true
  consistency:
    window_size: 5
    contradiction_threshold: 0.3
  latency:
    max_acceptable_ms: 2000
    percentiles: [50, 95, 99]
  memory_retention:
    decay_window: 10
    min_recall_score: 0.7
```

## Evaluation Metrics Output

```json
{
  "run_id": "eval-2025-02-15-001",
  "timestamp": "2025-02-15T14:30:00Z",
  "summary": {
    "overall_score": 0.82,
    "pass": true,
    "total_samples": 150,
    "evaluation_time_seconds": 12.4
  },
  "dimensions": {
    "semantic_accuracy": { "score": 0.87, "pass": true },
    "hallucination_risk": { "score": 0.91, "pass": true },
    "contextual_consistency": { "score": 0.78, "pass": true },
    "response_latency": { "p50_ms": 245, "p95_ms": 890, "p99_ms": 1420 },
    "memory_retention": { "score": 0.74, "pass": true }
  }
}
```

## CI/CD Pipeline

The GitHub Actions workflow (`.github/workflows/ci.yml`) runs on every push and PR:

1. **Lint** — Code quality checks with flake8
2. **Test** — Full PyTest suite with coverage reporting
3. **Validate** — Dataset schema validation
4. **Evaluate** — Sample evaluation run to verify pipeline integrity

## License

MIT
"# Adaptive-LLM-Evaluation-Memory-Optimization-Framework" 
