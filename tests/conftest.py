"""Shared fixtures for the test suite."""

import pytest
import json
import os


SAMPLE_DATASET_PATH = os.path.join(os.path.dirname(__file__), "..", "datasets", "sample_conversations.json")


@pytest.fixture
def sample_qa_pairs():
    return [
        ("Python is a high-level programming language.", "Python is a high-level interpreted language."),
        ("Machine learning learns from data.", "ML is a technique where systems learn from data patterns."),
        ("Docker packages applications in containers.", "Docker containerizes apps with dependencies."),
    ]


@pytest.fixture
def sample_conversation():
    return [
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris. It is known for the Eiffel Tower."},
        {"role": "user", "content": "What about Germany?"},
        {"role": "assistant", "content": "The capital of Germany is Berlin. It is the largest city in Germany."},
        {"role": "user", "content": "Which city has more people?"},
        {"role": "assistant", "content": "Paris has a larger population than Berlin in the metropolitan area."},
    ]


@pytest.fixture
def sample_key_facts():
    return [
        "capital of France is Paris",
        "Eiffel Tower is in Paris",
        "capital of Germany is Berlin",
    ]


@pytest.fixture
def hallucination_sample():
    return {
        "response": "Kubernetes was created by Google in 2014 and automates container deployment and scaling.",
        "source_context": "Kubernetes is an open-source container orchestration system originally designed by Google. It automates deploying, scaling, and operating application containers.",
        "reference": "Kubernetes was developed by Google for container orchestration.",
    }


@pytest.fixture
def sample_dataset():
    with open(SAMPLE_DATASET_PATH, "r") as f:
        return json.load(f)


@pytest.fixture
def config():
    return {
        "evaluation": {
            "semantic_accuracy": {"similarity_threshold": 0.5, "method": "tfidf_cosine"},
            "hallucination": {"confidence_threshold": 0.4, "check_entities": True},
            "consistency": {"window_size": 5, "contradiction_threshold": 0.3},
            "latency": {"max_acceptable_ms": 5000, "percentiles": [50, 95, 99]},
            "memory_retention": {"decay_window": 10, "min_recall_score": 0.5},
        }
    }
