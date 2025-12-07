import asyncio

import pytest

from backbone.app.game_logic import GameLogic


class StubBus:
    def __init__(self):
        self.published = []

    async def publish(self, payload):
        self.published.append(payload)


def test_handle_eye_event_center_scores_and_publishes():
    # Simulated gaze should add points and trigger a UI update
    bus = StubBus()
    logic = GameLogic(bus)
    event = {
        "source": "orchestrator",
        "module": "eye",
        "x": 0.5,
        "y": 0.5,
    }

    asyncio.run(logic.handle_event(event))

    assert logic.score == 5
    assert len(bus.published) == 1
    assert "Gaze at" in bus.published[0]["message"]
    assert bus.published[0]["score"] == 5


def test_handle_eye_event_outside_hot_zone_no_bonus():
    # Gaze just outside the zone should not change the score
    bus = StubBus()
    logic = GameLogic(bus)
    event = {
        "source": "orchestrator",
        "module": "eye",
        "x": 0.61,
        "y": 0.39,
    }

    asyncio.run(logic.handle_event(event))

    assert logic.score == 0
    assert len(bus.published) == 1
    assert "0.61" in bus.published[0]["message"]


def test_handle_event_ignores_non_orchestrator_sources():
    # Events not coming from the orchestrator should be ignored
    bus = StubBus()
    logic = GameLogic(bus)

    event = {"source": "ui", "module": "eye", "x": 0.5, "y": 0.5}
    asyncio.run(logic.handle_event(event))

    assert logic.score == 0
    assert bus.published == []


def test_handle_gesture_event_awards_bonus_for_finger_gun():
    # Confident FingerGun gestures should give the bonus points
    bus = StubBus()
    logic = GameLogic(bus)

    event = {
        "source": "orchestrator",
        "module": "gesture",
        "data": {
            "gesture_type": "FingerGun",
            "confidence": 0.93,
            "hand_position": {"x": 0.1, "y": 0.2},
        },
    }

    asyncio.run(logic.handle_event(event))

    assert logic.score == 10
    assert bus.published[0]["message"].startswith("Shot fired!")
    assert bus.published[0]["score"] == 10


def test_handle_ocr_event_increments_score_and_announces():
    # ocr event should add points and notify the UI
    bus = StubBus()
    logic = GameLogic(bus)

    asyncio.run(
        logic.handle_event(
        {
            "source": "orchestrator",
            "module": "ocr",
            "recognizedText": "Wizard",
        }
        )
    )

    assert logic.score == 10
    assert bus.published[0]["message"].startswith("Recognized card: Wizard")
