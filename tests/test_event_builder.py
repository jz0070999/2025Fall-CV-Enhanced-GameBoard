import uuid

from ml_model import event_builder


def test_build_gesture_event_contains_required_schema():
    # Event should include required json schema fields
    event = event_builder.build_gesture_event(
        gesture="FingerGun",
        confidence=0.88,
        hand_position={"x": 0.1, "y": 0.2, "z": -0.3},
    )

    uuid.UUID(event["eventId"])  # throws error if ID is incorrectly formatted
    assert event["module"] == "gesture"
    assert event["data"]["gesture_type"] == "FingerGun"
    assert event["data"]["hand_position"]["z"] == -0.3
    assert event["timestamp"].endswith("Z")


def test_build_gesture_event_preserves_boundary_confidences():
    # Confidence values at 0 and 1 should be allowed
    low_conf_event = event_builder.build_gesture_event("None", 0.0, {"x": 0, "y": 0, "z": 0})
    high_conf_event = event_builder.build_gesture_event("FingerGun", 1.0, {"x": 1, "y": 1, "z": 1})

    assert low_conf_event["data"]["confidence"] == 0.0
    assert high_conf_event["data"]["confidence"] == 1.0
