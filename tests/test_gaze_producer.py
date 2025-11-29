import uuid

import pytest

pytest.importorskip("mediapipe")
pytest.importorskip("cv2")

from backbone.app import gaze_producer
from backbone.app.gaze_producer import EyeEventResult


def test_make_gaze_event_includes_optional_confidence():
    # Event should include gaze point and stability value when provided
    event = gaze_producer.make_gaze_event(0.25, 0.75, 0.9)

    uuid.UUID(event["eventId"])  # throws error if ID value is incorrectly formatted
    assert event["module"] == "eye"
    assert event["data"]["gazePoint"] == {"x": 0.25, "y": 0.75}
    assert event["data"]["stability"] == 0.9
    assert event["timestamp"].endswith("Z")


def test_detect_gaze_returns_error_when_input_is_none():
    # None image bytes should return the default error result
    result = gaze_producer.detect_gaze(None)

    assert result.is_error()
    assert result.nx == 0.0
    assert result.confidence == 0.0


def test_detect_gaze_returns_landmarks_when_detector_succeeds():
    # Successful detector call should surface normalized gaze and landmarks
    class DummyResult:
        norm_x = 0.12
        norm_y = 0.34
        face_confidence = 0.87
        left_eye_outer = (1, 2)
        left_eye_inner = (3, 4)
        right_eye_inner = (5, 6)
        right_eye_outer = (7, 8)
        left_iris = (9, 10)
        right_iris = (11, 12)

    dummy_state = object()

    def fake_detect(image_bytes, state):
        assert image_bytes == b"frame"
        assert state is dummy_state
        return DummyResult()

    original_detector = gaze_producer.iris_detection.detect_with_landmarks
    gaze_producer.iris_detection.detect_with_landmarks = fake_detect
    try:
        result = gaze_producer.detect_gaze(b"frame", state=dummy_state)
    finally:
        gaze_producer.iris_detection.detect_with_landmarks = original_detector

    assert not result.is_error()
    assert result.nx == pytest.approx(0.12)
    assert result.landmarks["left_eye_outer"] == (1, 2)
    assert result.confidence == pytest.approx(0.87)


def test_eye_event_result_flags_zero_confidence_errors():
    # Zero confidence should set the error flag
    result = EyeEventResult(0.2, 0.4, 0.0)

    assert result.is_error()
    assert result.as_event()["data"]["gazePoint"] == {"x": 0.2, "y": 0.4}


def test_make_gaze_event_skips_stability_when_missing():
    # Stability field should be omitted when not provided
    event = gaze_producer.make_gaze_event(0.1, 0.9, None)

    assert "stability" not in event["data"]


def test_detect_gaze_converts_detector_exceptions_to_error():
    # Detector exceptions should return a safe default result
    def explode(*_args, **_kwargs):
        raise RuntimeError("boom")

    original_detector = gaze_producer.iris_detection.detect_with_landmarks
    gaze_producer.iris_detection.detect_with_landmarks = explode
    try:
        result = gaze_producer.detect_gaze(b"boom")
    finally:
        gaze_producer.iris_detection.detect_with_landmarks = original_detector

    assert result.is_error()
    assert result.landmarks is None
