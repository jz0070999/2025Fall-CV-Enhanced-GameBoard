from typing import Optional
from datetime import datetime
import uuid

from backbone.app import iris_detection
_GAZE_STATE = iris_detection.GazeEstimationState()


class EyeEventResult:
    def __init__(self, nx: float, ny: float, confidence: float, landmarks: Optional[dict] = None):
        self.nx = nx
        self.ny = ny
        self.confidence = confidence
        self.landmarks = landmarks
        self.error = confidence == 0.0

    def is_error(self):
        return self.error

    def as_event(self):
        return make_gaze_event(self.nx, self.ny, self.confidence)

    def __str__(self):
        # return f"EyeEventResult(nx={self.nx}, ny={self.ny}, confidence={self.confidence})"  
        return self.as_event()


# Label for identifying which module this data came from
MODULE_NAME = "eye"

# Builds a JSON event in the required schema using the gaze data


def make_gaze_event(nx, ny, conf):
    event = {
        "schemaVersion": "v1.0",
        "eventId": str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "module": MODULE_NAME,
        "eventType": "eye.gaze",
        "data": {
            "gazePoint": {"x": nx, "y": ny}
        }
    }
    # stability is optional meaning we only add it if we have a value for it
    if conf is not None:
        event["data"]["stability"] = conf
    return event


def detect_gaze(image_bytes: bytes, state: Optional[iris_detection.GazeEstimationState] = None) -> EyeEventResult:
    """Detect iris location and gaze from encoded image bytes."""
    if image_bytes is None:
        return EyeEventResult(0.0, 0.0, 0.0, None)

    try:
        detection_state = state or _GAZE_STATE
        result = iris_detection.detect_with_landmarks(image_bytes, detection_state)
        if result is None:
            return EyeEventResult(0.0, 0.0, 0.0, None)
        
        landmarks = {
            "left_eye_outer": result.left_eye_outer,
            "left_eye_inner": result.left_eye_inner,
            "right_eye_inner": result.right_eye_inner,
            "right_eye_outer": result.right_eye_outer,
            "left_iris": result.left_iris,
            "right_iris": result.right_iris,
        }
        return EyeEventResult(result.norm_x, result.norm_y, result.face_confidence, landmarks)
    except Exception:
        return EyeEventResult(0.0, 0.0, 0.0, None)