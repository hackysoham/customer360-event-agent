import json
import os
from typing import Optional

from ..ingestion.loader import StreamLoader
from ..orchestration.pipeline import Pipeline
from ..utils.llm import LLMProvider


class ReplayEngine:
    """Replays sorted history and live customer events through the pipeline."""

    def __init__(
        self,
        history_path: str,
        live_path: str,
        config_path: Optional[str] = None,
        llm_provider: Optional[LLMProvider] = None,
    ):
        self.config_path = config_path
        self.loader = StreamLoader(history_path, live_path)
        self.llm = llm_provider if llm_provider is not None else LLMProvider(mock_mode=True)
        self.pipeline = Pipeline(self.llm)
        self.checkpoints = []
        self.traces = []

    def run(self):
        events = self.loader.get_all_events_sorted()
        for evt in events:
            result = self.pipeline.process_event(evt)
            if result:
                self.checkpoints.append(result["checkpoint"].model_dump())
                self.traces.append(result["trace"])

    @staticmethod
    def _ensure_parent_dir(output_file: str):
        parent = os.path.dirname(output_file)
        if parent:
            os.makedirs(parent, exist_ok=True)

    def export_results(self, output_file: str):
        self._ensure_parent_dir(output_file)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(self.checkpoints, f, indent=2)

    def export_traces(self, output_file: str):
        self._ensure_parent_dir(output_file)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(self.traces, f, indent=2)
