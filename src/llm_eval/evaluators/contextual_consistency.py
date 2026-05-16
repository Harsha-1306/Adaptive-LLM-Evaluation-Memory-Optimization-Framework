"""Contextual consistency evaluation across multi-turn conversations."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContextualConsistencyEvaluator:
    """Evaluates coherence and consistency across conversation turns."""

    def __init__(self, window_size: int = 5, contradiction_threshold: float = 0.3):
        self.window_size = window_size
        self.contradiction_threshold = contradiction_threshold

    def evaluate(self, conversation: list[dict]) -> dict:
        """Evaluate contextual consistency of a conversation.

        Args:
            conversation: List of dicts with 'role' and 'content' keys.
        """
        if len(conversation) < 2:
            return {
                "score": 1.0, "breakdown": {}, "pass": True,
                "threshold": self.contradiction_threshold,
            }

        scores = {
            "topic_coherence": self._topic_coherence(conversation),
            "entity_consistency": self._entity_consistency(conversation),
            "response_relevance": self._response_relevance(conversation),
            "turn_transition_smoothness": self._turn_transition_smoothness(conversation),
        }

        composite = float(np.mean(list(scores.values())))

        return {
            "score": round(composite, 4),
            "breakdown": {k: round(v, 4) for k, v in scores.items()},
            "pass": composite >= (1.0 - self.contradiction_threshold),
            "threshold": self.contradiction_threshold,
            "num_turns": len(conversation),
        }

    def evaluate_batch(self, conversations: list[list[dict]]) -> dict:
        """Evaluate a batch of conversations."""
        results = [self.evaluate(conv) for conv in conversations]
        scores = [r["score"] for r in results]
        return {
            "mean_score": round(float(np.mean(scores)), 4),
            "std_score": round(float(np.std(scores)), 4),
            "pass_rate": round(sum(1 for r in results if r["pass"]) / len(results), 4),
            "total_conversations": len(results),
            "individual_results": results,
        }

    def _topic_coherence(self, conversation: list[dict]) -> float:
        """Measure topic drift across conversation using TF-IDF similarity."""
        texts = [turn["content"] for turn in conversation if turn["content"].strip()]
        if len(texts) < 2:
            return 1.0

        vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
        try:
            tfidf = vectorizer.fit_transform(texts)
        except ValueError:
            return 1.0

        # Compare consecutive turns within window
        similarities = []
        for i in range(1, len(texts)):
            window_start = max(0, i - self.window_size)
            for j in range(window_start, i):
                sim = cosine_similarity(tfidf[j : j + 1], tfidf[i : i + 1])[0][0]
                similarities.append(float(sim))

        return float(np.mean(similarities)) if similarities else 1.0

    def _entity_consistency(self, conversation: list[dict]) -> float:
        """Track entity mentions across turns for consistency."""
        entity_mentions = {}  # entity -> list of turn indices

        for i, turn in enumerate(conversation):
            tokens = set(turn["content"].split())
            # Track capitalized words as potential entities
            entities = {
                t for t in tokens
                if len(t) > 2 and t[0].isupper() and t.isalpha()
            }
            for entity in entities:
                entity_mentions.setdefault(entity, []).append(i)

        if not entity_mentions:
            return 1.0

        # Score based on entity re-occurrence (consistent entities appear multiple times)
        recurring = sum(1 for turns in entity_mentions.values() if len(turns) > 1)
        return min(1.0, recurring / max(len(entity_mentions) * 0.3, 1))

    def _response_relevance(self, conversation: list[dict]) -> float:
        """Score how relevant each response is to the preceding query."""
        pairs = []
        for i in range(len(conversation) - 1):
            if conversation[i]["role"] == "user" and conversation[i + 1]["role"] == "assistant":
                pairs.append((conversation[i]["content"], conversation[i + 1]["content"]))

        if not pairs:
            return 1.0

        vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
        scores = []
        for query, response in pairs:
            if not query.strip() or not response.strip():
                continue
            try:
                tfidf = vectorizer.fit_transform([query, response])
                sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
                scores.append(float(sim))
            except ValueError:
                scores.append(0.0)

        return float(np.mean(scores)) if scores else 1.0

    def _turn_transition_smoothness(self, conversation: list[dict]) -> float:
        """Measure smoothness of transitions between consecutive turns."""
        if len(conversation) < 2:
            return 1.0

        texts = [turn["content"] for turn in conversation]
        vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")

        try:
            tfidf = vectorizer.fit_transform(texts)
        except ValueError:
            return 1.0

        # Consecutive turn similarities
        transition_scores = []
        for i in range(1, len(texts)):
            sim = cosine_similarity(tfidf[i - 1 : i], tfidf[i : i + 1])[0][0]
            transition_scores.append(float(sim))

        # Penalize high variance (abrupt topic changes)
        mean_sim = float(np.mean(transition_scores))
        std_sim = float(np.std(transition_scores))
        smoothness = mean_sim * (1.0 - min(std_sim, 0.5))

        return max(0.0, min(1.0, smoothness))
