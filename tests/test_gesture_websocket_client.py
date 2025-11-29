import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import importlib.util
import pathlib
import sys

import pytest

pytest.importorskip("mediapipe")
pytest.importorskip("cv2")

import numpy as np

# Ensure ml_model.event_builder is importable as top-level module like production script
_event_builder_path = pathlib.Path(__file__).resolve().parents[1] / "ml_model" / "event_builder.py"
if "event_builder" not in sys.modules and _event_builder_path.exists():
    spec = importlib.util.spec_from_file_location("event_builder", _event_builder_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    sys.modules["event_builder"] = module

from ml_model import gesture_websocket_client as gwc


def _make_landmarks():
    points = [SimpleNamespace(x=0.0, y=0.0, z=0.0) for _ in range(21)]
    points[8] = SimpleNamespace(x=0.4, y=0.3, z=-0.1)
    points[0] = SimpleNamespace(x=0.2, y=0.2, z=0.0)
    return SimpleNamespace(landmark=points)


class DummyModel:
    def __init__(self, label, confidence):
        self._label = label
        self._confidence = confidence

    def predict(self, _features):
        return np.array([self._label])

    def predict_proba(self, _features):
        return np.array([[self._confidence, 1 - self._confidence]])


def test_send_gesture_event_builds_payload_and_sends():
    # Sending a gesture should build payload and push over websocket
    captured = {}

    client = object.__new__(gwc.GestureWebSocketClient)
    client.websocket = AsyncMock()

    def fake_builder(gesture, confidence, hand_position):
        captured["gesture"] = gesture
        captured["confidence"] = confidence
        captured["hand_position"] = hand_position
        return {"built": True}

    async def invoke():
        with patch("ml_model.gesture_websocket_client.build_gesture_event", fake_builder):
            await gwc.GestureWebSocketClient.send_gesture_event(
                client, "FingerGun", 0.92, _make_landmarks()
            )

    asyncio.run(invoke())

    assert captured["gesture"] == "FingerGun"
    assert pytest.approx(captured["confidence"]) == 0.92
    assert set(captured["hand_position"].keys()) == {"x", "y", "z"}
    client.websocket.send.assert_awaited_once()


def test_classify_gesture_returns_model_prediction_above_threshold():
    # High-confidence predictions should pass through
    client = object.__new__(gwc.GestureWebSocketClient)
    client.model = DummyModel("FingerGun", confidence=0.91)

    gesture, confidence = gwc.GestureWebSocketClient.classify_gesture(
        client, _make_landmarks()
    )

    assert gesture == "FingerGun"
    assert pytest.approx(confidence) == 0.91


def test_classify_gesture_returns_none_below_threshold():
    # Low-confidence predictions should be suppressed
    client = object.__new__(gwc.GestureWebSocketClient)
    client.model = DummyModel("FingerGun", confidence=0.5)

    gesture, confidence = gwc.GestureWebSocketClient.classify_gesture(
        client, _make_landmarks()
    )

    assert gesture == "None"
    assert pytest.approx(confidence) == 0.5
