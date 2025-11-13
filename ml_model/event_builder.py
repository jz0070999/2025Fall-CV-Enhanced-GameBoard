#This file should build the valid schema response for a given machine learning event
import uuid
from datetime import datetime

def build_gesture_event(gesture: str, confidence: float) -> dict:
    event = {
        "source": "orchestrator",
        "schemaVersion": "v1.0",
        "eventId": str(uuid.uuid4()),
        "eventType": "llm_response",
        "timestamp": datetime.utcnow().isoformat() + "Z", # type: ignore
        "module": "llm",
        "data": {
            "text": gesture,
            "intents": [
                {
                    "name": gesture,
                    "score": confidence,
                    "slots": {}
                }
            ],
        },
    }
    return event