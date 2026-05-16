"""Memory optimization strategies for conversation context."""

import numpy as np


class MemoryOptimizer:
    """Optimizes conversation memory using sliding window and summarization."""

    def __init__(self, max_tokens: int = 4096, strategy: str = "sliding_window"):
        self.max_tokens = max_tokens
        self.strategy = strategy

    def optimize(self, turns: list[dict], current_token_count: int = 0) -> dict:
        """Optimize conversation turns to fit within token budget."""
        if self.strategy == "sliding_window":
            return self._sliding_window(turns, current_token_count)
        elif self.strategy == "importance_weighted":
            return self._importance_weighted(turns, current_token_count)
        elif self.strategy == "recency_biased":
            return self._recency_biased(turns, current_token_count)
        return {"turns": turns, "strategy": "none", "tokens_removed": 0}

    def estimate_tokens(self, text: str) -> int:
        """Estimate token count (rough: ~4 chars per token)."""
        return max(1, len(text) // 4)

    def _sliding_window(self, turns: list[dict], current_tokens: int) -> dict:
        """Keep most recent turns that fit within token budget."""
        total_tokens = sum(self.estimate_tokens(t["content"]) for t in turns)
        budget = self.max_tokens - current_tokens

        if total_tokens <= budget:
            return {"turns": turns, "strategy": "sliding_window", "tokens_removed": 0}

        # Remove oldest turns until within budget
        kept = []
        running_tokens = 0
        for turn in reversed(turns):
            t = self.estimate_tokens(turn["content"])
            if running_tokens + t <= budget:
                kept.insert(0, turn)
                running_tokens += t
            else:
                break

        return {
            "turns": kept,
            "strategy": "sliding_window",
            "tokens_removed": total_tokens - running_tokens,
            "turns_removed": len(turns) - len(kept),
        }

    def _importance_weighted(self, turns: list[dict], current_tokens: int) -> dict:
        """Keep turns weighted by importance (question/answer pairs prioritized)."""
        budget = self.max_tokens - current_tokens

        # Score each turn
        scored_turns = []
        for i, turn in enumerate(turns):
            score = 0.0
            # Recency bonus
            score += (i + 1) / len(turns) * 0.4
            # Question turns are important (they set context)
            if turn["role"] == "user" and "?" in turn["content"]:
                score += 0.3
            # Longer responses often contain more info
            score += min(len(turn["content"]) / 500, 0.3)
            scored_turns.append((score, i, turn))

        # Sort by importance (keep highest scoring)
        scored_turns.sort(reverse=True)

        kept = []
        running_tokens = 0
        kept_indices = set()

        for score, idx, turn in scored_turns:
            t = self.estimate_tokens(turn["content"])
            if running_tokens + t <= budget:
                kept_indices.add(idx)
                running_tokens += t

        # Maintain original order
        kept = [turns[i] for i in sorted(kept_indices)]
        total_tokens = sum(self.estimate_tokens(t["content"]) for t in turns)

        return {
            "turns": kept,
            "strategy": "importance_weighted",
            "tokens_removed": total_tokens - running_tokens,
            "turns_removed": len(turns) - len(kept),
        }

    def _recency_biased(self, turns: list[dict], current_tokens: int) -> dict:
        """Keep recent turns with exponential decay for older turns."""
        budget = self.max_tokens - current_tokens
        n = len(turns)

        # Assign weights with exponential recency bias
        weights = np.exp(np.linspace(-2, 0, n))
        weights /= weights.sum()

        # Compute cumulative token budget per turn
        turn_tokens = [self.estimate_tokens(t["content"]) for t in turns]
        total_tokens = sum(turn_tokens)

        if total_tokens <= budget:
            return {"turns": turns, "strategy": "recency_biased", "tokens_removed": 0}

        # Always keep the last few turns
        min_keep = min(4, n)
        kept_indices = set(range(n - min_keep, n))
        running_tokens = sum(turn_tokens[i] for i in kept_indices)

        # Fill remaining budget by weight
        remaining = [(weights[i], i) for i in range(n - min_keep)]
        remaining.sort(reverse=True)

        for weight, idx in remaining:
            if running_tokens + turn_tokens[idx] <= budget:
                kept_indices.add(idx)
                running_tokens += turn_tokens[idx]

        kept = [turns[i] for i in sorted(kept_indices)]

        return {
            "turns": kept,
            "strategy": "recency_biased",
            "tokens_removed": total_tokens - running_tokens,
            "turns_removed": n - len(kept),
        }
