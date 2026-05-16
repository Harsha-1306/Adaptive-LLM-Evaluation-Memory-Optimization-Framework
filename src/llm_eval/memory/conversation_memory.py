"""Multi-turn conversation memory state management."""

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class ConversationTurn:
    role: str
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict = field(default_factory=dict)


class ConversationMemory:
    """Manages multi-turn conversation state with windowed retrieval."""

    def __init__(self, max_turns: int = 100):
        self.max_turns = max_turns
        self.turns: list[ConversationTurn] = []
        self.key_facts: list[str] = []
        self.entity_mentions: dict[str, list[int]] = {}

    def add_turn(self, role: str, content: str, metadata: dict = None) -> ConversationTurn:
        """Add a turn to the conversation."""
        turn = ConversationTurn(role=role, content=content, metadata=metadata or {})
        self.turns.append(turn)
        self._extract_entities(content, len(self.turns) - 1)

        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]

        return turn

    def add_key_fact(self, fact: str):
        """Register a key fact for retention tracking."""
        if fact not in self.key_facts:
            self.key_facts.append(fact)

    def get_recent(self, n: int = 10) -> list[dict]:
        """Get the most recent n turns."""
        recent = self.turns[-n:]
        return [{"role": t.role, "content": t.content} for t in recent]

    def get_window(self, start: int, end: int) -> list[dict]:
        """Get turns within a specific window."""
        window = self.turns[max(0, start):min(end, len(self.turns))]
        return [{"role": t.role, "content": t.content} for t in window]

    def get_full_history(self) -> list[dict]:
        """Get complete conversation history."""
        return [{"role": t.role, "content": t.content} for t in self.turns]

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Simple keyword search across conversation turns."""
        query_tokens = set(query.lower().split())
        scored = []
        for i, turn in enumerate(self.turns):
            turn_tokens = set(turn.content.lower().split())
            overlap = len(query_tokens & turn_tokens)
            if overlap > 0:
                scored.append((overlap / len(query_tokens), i, turn))

        scored.sort(reverse=True)
        return [
            {"role": t.role, "content": t.content, "turn_index": idx, "relevance": score}
            for score, idx, t in scored[:top_k]
        ]

    def get_stats(self) -> dict:
        """Get memory statistics."""
        return {
            "total_turns": len(self.turns),
            "user_turns": sum(1 for t in self.turns if t.role == "user"),
            "assistant_turns": sum(1 for t in self.turns if t.role == "assistant"),
            "key_facts_count": len(self.key_facts),
            "tracked_entities": len(self.entity_mentions),
        }

    def clear(self):
        """Reset conversation memory."""
        self.turns.clear()
        self.key_facts.clear()
        self.entity_mentions.clear()

    def _extract_entities(self, text: str, turn_idx: int):
        """Track entity mentions by turn index."""
        tokens = text.split()
        for token in tokens:
            if len(token) > 2 and token[0].isupper() and token.isalpha():
                self.entity_mentions.setdefault(token, []).append(turn_idx)
