import uuid
from datetime import datetime

def build_gesture_event(gesture: str, confidence: float, hand_position: dict) -> dict:
    """
    Build a gesture detection event following the team's schema
    
    Args:
        gesture: The detected gesture type (e.g., "FingerGun", "None")
        confidence: Confidence score from model (0.0 to 1.0)
        hand_position: Dict with x, y, z coordinates of index finger tip
    
    Returns:
        Event dict ready to send to API
    """
    event = {
        "source": "gesture_detector",
        "schemaVersion": "v1.0",
        "eventId": str(uuid.uuid4()),
        "eventType": "gesture_detected",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "module": "gesture",
        "data": {
            "gesture_type": gesture,
            "confidence": confidence,
            "hand_position": hand_position
        },
    }
    return event