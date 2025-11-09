import time
from typing import Optional
from datetime import datetime
import uuid

from backbone.app import iris_detection
from backbone.utils.capture_util import get_video_capture_api

_GAZE_STATE = iris_detection.GazeEstimationState()


class EyeEventResult:
    def __init__(self, nx: float, ny: float, confidence: float):
        self.nx = nx
        self.ny = ny
        self.confidence = confidence
        self.error = confidence == 0.0

    def is_error(self):
        return self.error

    def __str__(self):
        return make_gaze_event(self.nx, self.ny, self.confidence)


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
        return EyeEventResult(0.0, 0.0, 0.0)

    try:
        detection_state = state or _GAZE_STATE
        nx, ny, conf = iris_detection.detect(image_bytes, detection_state)
        return EyeEventResult(nx, ny, conf)
    except Exception:
        return EyeEventResult(0.0, 0.0, 0.0)


def demo():
    """Run a standalone OpenCV demo that visualizes live gaze tracking."""
    import cv2
    window_name = "Iris Tracking Demo"
    # AVFoundation backend gives reliable access to the default Mac camera.
    cap = cv2.VideoCapture(0, get_video_capture_api())
    if not cap.isOpened():
        print("Unable to open the camera stream (index 0).")
        return

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)

    state = iris_detection.GazeEstimationState()
    last_print_ts = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to grab frame from camera; exiting demo loop.")
                break

            height, width = frame.shape[:2]
            result, _face_conf, state = iris_detection.estimate_gaze_from_frame(
                frame, state
            )

            if result is None:
                cv2.putText(
                    frame, "Face not detected",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )
            else:
                gaze_event = EyeEventResult(
                    result.norm_x, result.norm_y, result.face_confidence
                )

                iris_detection.draw_gaze_rays_2d(
                    frame,
                    result.left_eye_outer,
                    result.left_eye_inner,
                    result.right_eye_inner,
                    result.right_eye_outer,
                    result.left_iris,
                    result.right_iris,
                )

                iris_detection.draw_crosshair(
                    frame, result.cursor, 24, 10, (0, 0, 255), 2
                )

                cv2.putText(
                    frame,
                    f"nx={gaze_event.nx:.2f} ny={gaze_event.ny:.2f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    frame,
                    f"face_conf={gaze_event.confidence:.2f}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

                now = time.time()
                if now - last_print_ts > 0.5:
                    print(make_gaze_event(
                        gaze_event.nx, gaze_event.ny, gaze_event.confidence
                    ))
                    last_print_ts = now

            cv2.putText(
                frame,
                "Press q or ESC to quit",
                (10, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break

    finally:
        cap.release()
        cv2.destroyWindow(window_name)
