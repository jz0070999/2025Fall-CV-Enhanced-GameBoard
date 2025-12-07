from typing import Dict, Any
import asyncio
import time
from json_schemas.runtime_validator import validate_event, ensure_base_fields

# Methods without prefixed _ are meant to be called externally such as by main.py or specifically the event bus
# Methods with prefixed _ are internal helper methods not to be called outside of this file.

class Orchestrator:
    def __init__(self, event_bus):
        self.event_bus = event_bus
        self.queue = asyncio.Queue()

    async def start(self):
        print("[Orchestrator] Starting event normalization loop...")
        asyncio.create_task(self._process_events())

    async def handle_event(self, event: Dict[str, Any]):
        if event.get('source') == 'orchestrator' or 'module' not in event:
            return  # avoids processing own events, initially I got stuck in infinite feedback loop
        await self.queue.put(event)

    async def _process_events(self):
        while True:
            event = await self.queue.get()
            normalized = self._normalize_event(event)
            if not normalized:
                continue
            await self._publish_normalized_event(normalized)

    def _normalize_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        normalized = event.copy()

        if "data" in normalized and isinstance(normalized["data"], dict):
            if normalized.get("module") not in ("ocr", "llm", "gesture"):
                for key, value in normalized["data"].items():
                    if key not in normalized:
                        normalized[key] = value

        if "module" not in normalized:
            if "gesture_type" in normalized.get("data", {}):
                normalized["module"] = "gesture"
            elif "value" in normalized:
                normalized["module"] = "card"
            elif "recognizedText" in normalized or "recognizedText" in normalized.get("data", {}):
                normalized["module"] = "ocr"
            elif "prompt" in normalized or "text" in normalized:
                normalized["module"] = "llm"

        normalized = ensure_base_fields(normalized)

        valid, error = validate_event(normalized)
        if not valid:
            normalized['validated'] = False
            print(f"[Orchestrator] Invalid event: {error}")
            return None

        normalized['validated'] = True
        return normalized
    
    async def _publish_normalized_event(self, normalized_event: Dict[str, Any]):
        await self.event_bus.publish({
            **normalized_event,
            'source': 'orchestrator'
        })