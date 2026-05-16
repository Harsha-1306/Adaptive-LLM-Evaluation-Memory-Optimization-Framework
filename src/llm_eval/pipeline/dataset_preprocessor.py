"""Dataset preprocessing and normalization for evaluation pipelines."""

import re
import json
from pathlib import Path


class DatasetPreprocessor:
    """Preprocesses and normalizes evaluation datasets."""

    def __init__(self, lowercase: bool = False, strip_html: bool = True,
                 min_length: int = 5, max_length: int = 10000):
        self.lowercase = lowercase
        self.strip_html = strip_html
        self.min_length = min_length
        self.max_length = max_length

    def load_dataset(self, path: str) -> list[dict]:
        """Load dataset from JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else data.get("samples", [])

    def preprocess(self, samples: list[dict]) -> dict:
        """Preprocess a list of evaluation samples."""
        processed = []
        skipped = []

        for i, sample in enumerate(samples):
            cleaned = self._clean_sample(sample)
            if cleaned is None:
                skipped.append({"index": i, "reason": "failed_validation"})
                continue
            if not self._validate_length(cleaned):
                skipped.append({"index": i, "reason": "length_violation"})
                continue
            processed.append(cleaned)

        return {
            "samples": processed,
            "total_input": len(samples),
            "total_processed": len(processed),
            "total_skipped": len(skipped),
            "skipped_details": skipped,
        }

    def preprocess_conversation(self, conversation: list[dict]) -> list[dict]:
        """Preprocess a conversation (list of turns)."""
        cleaned = []
        for turn in conversation:
            if "role" not in turn or "content" not in turn:
                continue
            content = self._clean_text(turn["content"])
            if content and len(content) >= self.min_length:
                cleaned.append({"role": turn["role"], "content": content})
        return cleaned

    def save_processed(self, data: dict, output_path: str):
        """Save processed dataset to JSON."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _clean_sample(self, sample: dict) -> dict | None:
        """Clean a single evaluation sample."""
        if not isinstance(sample, dict):
            return None

        cleaned = {}
        for key, value in sample.items():
            if isinstance(value, str):
                cleaned[key] = self._clean_text(value)
            elif isinstance(value, list):
                if all(isinstance(v, dict) for v in value):
                    cleaned[key] = self.preprocess_conversation(value)
                else:
                    cleaned[key] = [
                        self._clean_text(v) if isinstance(v, str) else v
                        for v in value
                    ]
            else:
                cleaned[key] = value

        return cleaned

    def _clean_text(self, text: str) -> str:
        """Clean and normalize text content."""
        if not isinstance(text, str):
            return ""
        if self.strip_html:
            text = re.sub(r"<[^>]+>", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        if self.lowercase:
            text = text.lower()
        return text

    def _validate_length(self, sample: dict) -> bool:
        """Validate text lengths in sample."""
        for value in sample.values():
            if isinstance(value, str):
                if len(value) < self.min_length or len(value) > self.max_length:
                    return False
        return True
