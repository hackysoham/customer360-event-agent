import json
from typing import List, Tuple

from ..utils.models import Event


def parse_jsonl(filepath: str) -> Tuple[List[Event], int]:
    """Parse a JSONL file into validated Event objects, tracking skipped lines."""
    events: List[Event] = []
    skipped = 0
    with open(filepath, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
                events.append(Event(**data))
            except Exception as exc:
                skipped += 1
                print(f"Skipping invalid event at {filepath}:{line_no} ({type(exc).__name__})")
    return events, skipped


class StreamLoader:
    """Loads history and live JSONL streams and sorts events by event_time."""

    def __init__(self, history_path: str, live_path: str):
        self.history_events, history_skipped = parse_jsonl(history_path)
        self.live_events, live_skipped = parse_jsonl(live_path)
        self.skipped_count = history_skipped + live_skipped

    def get_all_events_sorted(self) -> List[Event]:
        all_events = self.history_events + self.live_events
        # Sort by (event_time, event_id) for deterministic ordering of out-of-order events
        all_events.sort(key=lambda evt: (evt.event_time, evt.event_id))
        return all_events
