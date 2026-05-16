"""Dataset schema validation for evaluation pipelines."""


REQUIRED_FIELDS_BY_TYPE = {
    "qa_pair": {"expected", "generated"},
    "conversation": {"conversation"},
    "hallucination": {"response", "source_context"},
    "memory": {"conversation", "key_facts"},
}


class DatasetValidator:
    """Validates evaluation dataset schema and integrity."""

    def __init__(self, strict: bool = False):
        self.strict = strict

    def validate(self, samples: list[dict], dataset_type: str = "qa_pair") -> dict:
        """Validate dataset against expected schema."""
        required = REQUIRED_FIELDS_BY_TYPE.get(dataset_type, set())
        errors = []
        warnings = []

        if not samples:
            errors.append({"type": "empty_dataset", "message": "Dataset is empty"})
            return self._result(False, errors, warnings, 0)

        for i, sample in enumerate(samples):
            if not isinstance(sample, dict):
                errors.append({"index": i, "type": "invalid_type", "message": "Sample is not a dict"})
                continue

            missing = required - set(sample.keys())
            if missing:
                errors.append({
                    "index": i, "type": "missing_fields",
                    "message": f"Missing required fields: {missing}",
                })

            # Check for empty values
            for field in required & set(sample.keys()):
                val = sample[field]
                if isinstance(val, str) and not val.strip():
                    warnings.append({
                        "index": i, "type": "empty_field",
                        "message": f"Field '{field}' is empty",
                    })
                elif isinstance(val, list) and len(val) == 0:
                    warnings.append({
                        "index": i, "type": "empty_list",
                        "message": f"Field '{field}' is an empty list",
                    })

            # Validate conversation structure
            if "conversation" in sample and isinstance(sample["conversation"], list):
                for j, turn in enumerate(sample["conversation"]):
                    if not isinstance(turn, dict):
                        errors.append({
                            "index": i, "turn": j, "type": "invalid_turn",
                            "message": "Conversation turn is not a dict",
                        })
                    elif "role" not in turn or "content" not in turn:
                        errors.append({
                            "index": i, "turn": j, "type": "missing_turn_fields",
                            "message": "Turn missing 'role' or 'content'",
                        })

        is_valid = len(errors) == 0 if self.strict else not any(
            e["type"] in ("empty_dataset", "invalid_type") for e in errors
        )

        return self._result(is_valid, errors, warnings, len(samples))

    def validate_file(self, path: str, dataset_type: str = "qa_pair") -> dict:
        """Validate a dataset file."""
        import json
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError) as e:
            return self._result(
                False, [{"type": "file_error", "message": str(e)}], [], 0
            )

        samples = data if isinstance(data, list) else data.get("samples", [])
        return self.validate(samples, dataset_type)

    def _result(self, valid: bool, errors: list, warnings: list, total: int) -> dict:
        return {
            "valid": valid,
            "total_samples": total,
            "errors": errors,
            "warnings": warnings,
            "error_count": len(errors),
            "warning_count": len(warnings),
        }
