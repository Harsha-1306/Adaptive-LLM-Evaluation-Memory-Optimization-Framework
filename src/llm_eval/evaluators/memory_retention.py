"""Memory retention evaluation for multi-turn conversations."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class MemoryRetentionEvaluator:
    """Evaluates how well an LLM retains and recalls information across turns."""

    def __init__(self, decay_window: int = 10, min_recall_score: float = 0.7):
        self.decay_window = decay_window
        self.min_recall_score = min_recall_score

    def evaluate(self, conversation: list[dict], key_facts: list[str]) -> dict:
        """Evaluate memory retention across a conversation.

        Args:
            conversation: List of dicts with 'role' and 'content'.
            key_facts: List of key facts that should be retained.
        """
        if not key_facts or not conversation:
            return {"score": 1.0, "breakdown": {}, "pass": True}

        scores = {
            "fact_recall": self._fact_recall_score(conversation, key_facts),
            "temporal_retention": self._temporal_retention(conversation, key_facts),
            "retrieval_precision": self._retrieval_precision(conversation, key_facts),
        }

        composite = float(np.mean(list(scores.values())))

        return {
            "score": round(composite, 4),
            "breakdown": {k: round(v, 4) for k, v in scores.items()},
            "pass": composite >= self.min_recall_score,
            "threshold": self.min_recall_score,
            "num_key_facts": len(key_facts),
            "num_turns": len(conversation),
        }

    def evaluate_batch(self, samples: list[dict]) -> dict:
        """Evaluate batch. Each dict needs 'conversation' and 'key_facts'."""
        results = [
            self.evaluate(s["conversation"], s["key_facts"]) for s in samples
        ]
        scores = [r["score"] for r in results]
        return {
            "mean_score": round(float(np.mean(scores)), 4),
            "std_score": round(float(np.std(scores)), 4),
            "pass_rate": round(sum(1 for r in results if r["pass"]) / len(results), 4),
            "total_samples": len(results),
            "individual_results": results,
        }

    def _fact_recall_score(self, conversation: list[dict], key_facts: list[str]) -> float:
        """Score how many key facts are recalled in assistant responses."""
        assistant_text = " ".join(
            turn["content"]
            for turn in conversation
            if turn["role"] == "assistant"
        ).lower()

        if not assistant_text.strip():
            return 0.0

        recalled = 0
        for fact in key_facts:
            fact_tokens = set(fact.lower().split())
            text_tokens = set(assistant_text.split())
            overlap = len(fact_tokens & text_tokens) / len(fact_tokens)
            if overlap >= 0.5:  # At least 50% token overlap
                recalled += 1

        return recalled / len(key_facts)

    def _temporal_retention(self, conversation: list[dict], key_facts: list[str]) -> float:
        """Measure retention decay over conversation length."""
        assistant_turns = [
            (i, turn["content"])
            for i, turn in enumerate(conversation)
            if turn["role"] == "assistant"
        ]

        if not assistant_turns:
            return 0.0

        # Split into early and late halves
        mid = len(assistant_turns) // 2
        early_text = " ".join(content for _, content in assistant_turns[:max(mid, 1)]).lower()
        late_text = " ".join(content for _, content in assistant_turns[max(mid, 1):]).lower()

        early_recall = self._text_fact_overlap(early_text, key_facts)
        late_recall = self._text_fact_overlap(late_text, key_facts) if late_text.strip() else early_recall

        # Retention = late recall relative to early recall
        if early_recall == 0:
            return late_recall

        retention_ratio = late_recall / early_recall if early_recall > 0 else 0.0
        return min(1.0, retention_ratio)

    def _retrieval_precision(self, conversation: list[dict], key_facts: list[str]) -> float:
        """Score precision of fact retrieval when prompted."""
        # Find turns where user asks about facts and check assistant response
        user_query_response_pairs = []
        for i in range(len(conversation) - 1):
            if conversation[i]["role"] == "user" and conversation[i + 1]["role"] == "assistant":
                user_query_response_pairs.append(
                    (conversation[i]["content"], conversation[i + 1]["content"])
                )

        if not user_query_response_pairs:
            return 1.0

        # Check if responses contain relevant facts when queries mention them
        vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
        fact_text = " ".join(key_facts)
        precision_scores = []

        for query, response in user_query_response_pairs:
            try:
                texts = [fact_text, query, response]
                tfidf = vectorizer.fit_transform(texts)
                query_fact_sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]

                # Only evaluate if query is fact-related
                if query_fact_sim > 0.1:
                    response_fact_sim = cosine_similarity(tfidf[0:1], tfidf[2:3])[0][0]
                    precision_scores.append(float(response_fact_sim))
            except ValueError:
                continue

        return float(np.mean(precision_scores)) if precision_scores else 1.0

    def _text_fact_overlap(self, text: str, facts: list[str]) -> float:
        """Compute overlap between text and key facts."""
        text_tokens = set(text.split())
        if not text_tokens:
            return 0.0

        recalled = 0
        for fact in facts:
            fact_tokens = set(fact.lower().split())
            overlap = len(fact_tokens & text_tokens) / len(fact_tokens)
            if overlap >= 0.4:
                recalled += 1

        return recalled / len(facts)
