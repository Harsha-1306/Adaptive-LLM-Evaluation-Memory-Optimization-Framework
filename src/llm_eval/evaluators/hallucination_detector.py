"""Hallucination detection via entity grounding and claim verification."""

import re
from collections import Counter


class HallucinationDetector:
    """Detects hallucinated content by verifying claims against source context."""

    def __init__(self, confidence_threshold: float = 0.6, check_entities: bool = True):
        self.confidence_threshold = confidence_threshold
        self.check_entities = check_entities

    def evaluate(self, response: str, source_context: str, reference: str = "") -> dict:
        """Evaluate hallucination risk in a generated response."""
        scores = {}

        # Entity grounding check
        if self.check_entities:
            entity_score = self._entity_grounding_score(response, source_context)
            scores["entity_grounding"] = entity_score

        # Claim overlap verification
        claim_score = self._claim_overlap_score(response, source_context)
        scores["claim_overlap"] = claim_score

        # Novel assertion detection
        novelty_ratio = self._novel_assertion_ratio(response, source_context)
        scores["unsupported_ratio"] = novelty_ratio

        # Reference alignment (if reference available)
        if reference:
            ref_score = self._reference_alignment(response, reference)
            scores["reference_alignment"] = ref_score

        # Composite score (lower unsupported ratio = better)
        grounding_scores = [v for k, v in scores.items() if k != "unsupported_ratio"]
        composite = sum(grounding_scores) / len(grounding_scores) if grounding_scores else 0.0
        # Penalize high unsupported ratio
        composite = composite * (1.0 - 0.5 * scores["unsupported_ratio"])

        return {
            "score": round(composite, 4),
            "breakdown": {k: round(v, 4) for k, v in scores.items()},
            "pass": composite >= self.confidence_threshold,
            "threshold": self.confidence_threshold,
            "hallucination_risk": round(1.0 - composite, 4),
        }

    def evaluate_batch(self, samples: list[dict]) -> dict:
        """Evaluate batch of samples. Each dict needs 'response', 'source_context'."""
        results = [
            self.evaluate(
                s["response"], s["source_context"], s.get("reference", "")
            )
            for s in samples
        ]
        scores = [r["score"] for r in results]
        import numpy as np

        return {
            "mean_score": round(float(np.mean(scores)), 4),
            "std_score": round(float(np.std(scores)), 4),
            "pass_rate": round(sum(1 for r in results if r["pass"]) / len(results), 4),
            "mean_hallucination_risk": round(
                float(np.mean([r["hallucination_risk"] for r in results])), 4
            ),
            "total_samples": len(results),
            "individual_results": results,
        }

    def _extract_entities(self, text: str) -> set:
        """Extract capitalized named entities (simple heuristic)."""
        # Match sequences of capitalized words (2+ chars)
        pattern = r"\b[A-Z][a-zA-Z]{1,}\b(?:\s+[A-Z][a-zA-Z]{1,}\b)*"
        matches = re.findall(pattern, text)
        # Filter common sentence starters
        stop_entities = {
            "The", "This", "That", "These", "Those", "It", "They",
            "We", "You", "He", "She", "However", "Moreover", "Furthermore",
            "Additionally", "Therefore", "Nevertheless", "Although",
        }
        return {m for m in matches if m not in stop_entities}

    def _entity_grounding_score(self, response: str, context: str) -> float:
        """Score how well response entities are grounded in context."""
        response_entities = self._extract_entities(response)
        context_entities = self._extract_entities(context)
        context_lower = context.lower()

        if not response_entities:
            return 1.0  # No entities to hallucinate

        grounded = sum(
            1
            for e in response_entities
            if e in context_entities or e.lower() in context_lower
        )
        return grounded / len(response_entities)

    def _claim_overlap_score(self, response: str, context: str) -> float:
        """Score overlap of response claims with source context."""
        response_sentences = self._split_sentences(response)
        if not response_sentences:
            return 1.0

        context_tokens = set(context.lower().split())
        supported = 0

        for sentence in response_sentences:
            sent_tokens = set(sentence.lower().split())
            if not sent_tokens:
                continue
            overlap = len(sent_tokens & context_tokens) / len(sent_tokens)
            if overlap >= 0.3:  # At least 30% token overlap
                supported += 1

        return supported / len(response_sentences)

    def _novel_assertion_ratio(self, response: str, context: str) -> float:
        """Compute ratio of assertions not found in context."""
        response_bigrams = self._get_bigrams(response.lower())
        context_bigrams = self._get_bigrams(context.lower())

        if not response_bigrams:
            return 0.0

        novel = sum(1 for bg in response_bigrams if bg not in context_bigrams)
        return novel / len(response_bigrams)

    def _reference_alignment(self, response: str, reference: str) -> float:
        """Score alignment with ground truth reference."""
        ref_tokens = Counter(reference.lower().split())
        resp_tokens = Counter(response.lower().split())

        overlap = sum((ref_tokens & resp_tokens).values())
        total = sum(ref_tokens.values())
        return overlap / total if total > 0 else 0.0

    def _split_sentences(self, text: str) -> list:
        """Split text into sentences."""
        sentences = re.split(r"[.!?]+", text)
        return [s.strip() for s in sentences if s.strip()]

    def _get_bigrams(self, text: str) -> set:
        """Extract word bigrams from text."""
        tokens = text.split()
        return set(tuple(tokens[i : i + 2]) for i in range(len(tokens) - 1))
