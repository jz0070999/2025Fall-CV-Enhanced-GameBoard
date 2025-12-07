from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("mediapipe")
pytest.importorskip("cv2")

from ui_overlay_charades import party_charades_cv as pcv


def test_norm_uppercases_and_strips_whitespace():
    # Normalization should trim and uppercase text
    assert pcv._norm("  deer\n") == "DEER"


def test_map_card_for_game_merges_moose_into_deer():
    # Moose cards should be treated as deer
    assert pcv.map_card_for_game("MOOSE") == "DEER"
    assert pcv.map_card_for_game("WIZARD") == "WIZARD"


def test_point_in_rect_inclusive_edges():
    # Points right on the boundary should count as inside
    rect = (10, 20, 30, 40)
    assert pcv.point_in_rect(10, 20, rect)
    assert pcv.point_in_rect(30, 40, rect)
    assert not pcv.point_in_rect(9, 19, rect)


def test_stable_card_from_history_requires_min_support():
    # If support is too low, no card should be chosen
    card, conf, bbox, count = pcv.stable_card_from_history(
        history=[[("DEER", 15, (0, 0, 10, 10))]],
        min_support=2,
        min_confidence=25.0,
    )

    assert card is None
    assert conf is None
    assert bbox is None
    assert count == 0


def test_stable_card_from_history_selects_highest_avg_conf():
    # Card with enough support and highest average confidence wins
    history = [
        [("DEER", 40, (1, 2, 3, 4))],
        [("DEER", 50, (2, 3, 4, 5)), ("WIZARD", 90, (0, 0, 1, 1))],
        [("DEER", 80, (5, 6, 7, 8))],
    ]

    card, conf, bbox, count = pcv.stable_card_from_history(history, min_support=2, min_confidence=30)

    assert card == "DEER"
    assert conf == pytest.approx(np.mean([40, 50, 80]))
    assert bbox == {"x": 5, "y": 6, "w": 7, "h": 8}
    assert count == 3


def test_check_gesture_for_card_routes_moose_to_deer():
    # Moose cards should call the deer pose detector
    invoked = {"deer": 0}

    def fake_deer(lms, w, h):
        invoked["deer"] += 1
        assert (w, h) == (640, 480)
        return True

    def should_not_call(*_args, **_kwargs):
        raise AssertionError("Unexpected pose function call")

    with ExitStack() as stack:
        stack.enter_context(patch.object(pcv, "is_deer_pose", fake_deer))
        stack.enter_context(patch.object(pcv, "is_wizard_pose", should_not_call))
        stack.enter_context(patch.object(pcv, "is_pirate_pose", should_not_call))
        stack.enter_context(patch.object(pcv, "is_shark_pose", should_not_call))
        stack.enter_context(patch.object(pcv, "is_knight_pose", should_not_call))
        pose = SimpleNamespace()  # not inspected by fake_deer
        assert pcv.check_gesture_for_card("moose", pose, (480, 640, 3))
    assert invoked["deer"] == 1


def test_extract_card_roi_returns_center_slice():
    # Extracted ROI should cover the middle portion of the frame
    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    roi, x1, y1 = pcv.extract_card_roi(frame)

    assert roi.shape == (100, 200, 3)
    assert (x1, y1) == (100, 50)
