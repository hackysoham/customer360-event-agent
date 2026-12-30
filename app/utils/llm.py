from typing import Any, Dict


class LLMProvider:
    """Provider abstraction with a deterministic mock baseline for offline replay."""

    def __init__(self, mock_mode: bool = True):
        self.mock_mode = mock_mode

    def generate(self, prompt: str, schema: Any = None) -> Dict[str, Any]:
        if self.mock_mode:
            return self._mock_generate(prompt)
        raise NotImplementedError("Live LLM mode requires configuring an API provider adapter.")

    def _mock_generate(self, prompt: str) -> Dict[str, Any]:
        prompt_lower = prompt.lower()
        if "life-event" in prompt_lower:
            if "hospital" in prompt_lower or "medical" in prompt_lower:
                return {"inferred_state": "medical_hardship", "confidence": "high"}
            if "baby" in prompt_lower or "child" in prompt_lower:
                return {"inferred_state": "new_child_life_event", "confidence": "high"}
            return {"inferred_state": "no_significant_event", "confidence": "medium"}

        return {"output": "mock_response"}
