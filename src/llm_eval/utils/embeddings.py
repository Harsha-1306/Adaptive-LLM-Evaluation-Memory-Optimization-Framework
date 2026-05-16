"""Vector embedding operations for semantic comparison."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class EmbeddingEngine:
    """Lightweight TF-IDF based embedding engine for evaluation."""

    def __init__(self, max_features: int = 10000):
        self.max_features = max_features
        self._vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english")
        self._fitted = False

    def fit(self, corpus: list[str]):
        """Fit vectorizer on a corpus."""
        self._vectorizer.fit(corpus)
        self._fitted = True

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts to TF-IDF vectors."""
        if not self._fitted:
            return self._vectorizer.fit_transform(texts).toarray()
        return self._vectorizer.transform(texts).toarray()

    def cosine_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

    def pairwise_similarity(self, texts: list[str]) -> np.ndarray:
        """Compute pairwise cosine similarity matrix."""
        from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
        vectors = self.encode(texts)
        return sklearn_cosine(vectors)
