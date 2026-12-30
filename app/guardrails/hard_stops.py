import re
from typing import Any, Iterator, Optional

from ..utils.models import Event


def _iter_string_values(value: Any) -> Iterator[str]:
    """Yield all string leaf values from a nested payload structure."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_string_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_string_values(item)


class Guardrail:
    """Deterministic pre-LLM hard-stop guardrail for legal and fraud signals."""

    DEFAULT_PATTERNS = (
        r"\blawsuit\b",
        r"\battorney\b",
        r"\blegal action\b",
        r"\bfraud\b",
        r"\bscam\b",
        r"\bhacked\b",
        r"\bstolen\b",
    )

    def __init__(self, patterns: Optional[tuple] = None):
        raw_patterns = patterns if patterns is not None else self.DEFAULT_PATTERNS
        self.legal_fraud_patterns = [re.compile(pattern, re.IGNORECASE) for pattern in raw_patterns]

    def check_event(self, event: Event) -> Optional[str]:
        """Scan payload string values (excluding dict keys) for hard-stop triggers."""
        for text in _iter_string_values(event.payload):
            for pattern in self.legal_fraud_patterns:
                if pattern.search(text):
                    return "HALT_LEGAL_FRAUD_ESCALATION"
        return None
