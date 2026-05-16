"""Text tokenization helpers."""

import re


def word_tokenize(text: str) -> list[str]:
    """Simple word tokenizer."""
    return re.findall(r"\b\w+\b", text.lower())


def sentence_tokenize(text: str) -> list[str]:
    """Split text into sentences."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def ngrams(tokens: list[str], n: int) -> list[tuple]:
    """Generate n-grams from token list."""
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def char_count(text: str) -> int:
    return len(text)


def word_count(text: str) -> int:
    return len(word_tokenize(text))


def estimate_tokens(text: str) -> int:
    """Rough token count estimate (~4 chars per token)."""
    return max(1, len(text) // 4)
