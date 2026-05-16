"""Semantic accuracy evaluation using TF-IDF cosine similarity and n-gram overlap."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter


class SemanticAccuracyEvaluator:
    """Measures semantic similarity between expected and generated responses."""

    def __init__(self, similarity_threshold: float = 0.75, method: str = "tfidf_cosine"):
        self.similarity_threshold = similarity_threshold
        self.method = method
        self._vectorizer = TfidfVectorizer(
            max_features=10000,
            stop_words="english",
            ngram_range=(1, 2),
        )

    def evaluate(self, expected: str, generated: str) -> dict:
        """Evaluate semantic accuracy between expected and generated text."""
        scores = {
            "tfidf_cosine": self._tfidf_cosine_similarity(expected, generated),
            "ngram_precision": self._ngram_overlap(expected, generated, n=2),
            "token_recall": self._token_recall(expected, generated),
        }

        primary_score = scores.get(self.method, scores["tfidf_cosine"])
        weighted_score = (
            0.5 * scores["tfidf_cosine"]
            + 0.3 * scores["ngram_precision"]
            + 0.2 * scores["token_recall"]
        )

        return {
            "score": round(weighted_score, 4),
            "primary_score": round(primary_score, 4),
            "breakdown": {k: round(v, 4) for k, v in scores.items()},
            "pass": weighted_score >= self.similarity_threshold,
            "threshold": self.similarity_threshold,
        }

    def evaluate_batch(self, pairs: list[tuple[str, str]]) -> dict:
        """Evaluate a batch of (expected, generated) pairs."""
        results = [self.evaluate(exp, gen) for exp, gen in pairs]
        scores = [r["score"] for r in results]
        return {
            "mean_score": round(np.mean(scores), 4),
            "std_score": round(np.std(scores), 4),
            "min_score": round(np.min(scores), 4),
            "max_score": round(np.max(scores), 4),
            "pass_rate": round(sum(1 for r in results if r["pass"]) / len(results), 4),
            "total_samples": len(results),
            "individual_results": results,
        }

    def _tfidf_cosine_similarity(self, text_a: str, text_b: str) -> float:
        """Compute TF-IDF weighted cosine similarity."""
        if not text_a.strip() or not text_b.strip():
            return 0.0
        try:
            tfidf_matrix = self._vectorizer.fit_transform([text_a, text_b])
            sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            return float(max(0.0, min(1.0, sim)))
        except ValueError:
            return 0.0

    def _ngram_overlap(self, reference: str, candidate: str, n: int = 2) -> float:
        """Compute n-gram precision (BLEU-like)."""
        ref_tokens = reference.lower().split()
        cand_tokens = candidate.lower().split()

        if len(cand_tokens) < n:
            return 0.0

        ref_ngrams = Counter(
            tuple(ref_tokens[i : i + n]) for i in range(len(ref_tokens) - n + 1)
        )
        cand_ngrams = Counter(
            tuple(cand_tokens[i : i + n]) for i in range(len(cand_tokens) - n + 1)
        )

        overlap = sum((ref_ngrams & cand_ngrams).values())
        total = sum(cand_ngrams.values())
        return overlap / total if total > 0 else 0.0

    def _token_recall(self, reference: str, candidate: str) -> float:
        """Compute token-level recall against reference."""
        ref_tokens = set(reference.lower().split())
        cand_tokens = set(candidate.lower().split())

        if not ref_tokens:
            return 0.0

        overlap = ref_tokens & cand_tokens
        return len(overlap) / len(ref_tokens)
