import random
import time

import numpy as np
import pytest

pytest.importorskip("mediapipe")
pytest.importorskip("cv2")

from ui import duck_hunt_overlay

def test_dist_zero_when_points_identical():
    # Should return zero when both points are the same
    assert duck_hunt_overlay.dist((3, 4), (3, 4)) == 0.0


def test_random_target_within_drawable_area():
    # make sure the randomly placed target stays inside the visible play area
    random.seed(1)
    x, y = duck_hunt_overlay.random_target(640, 480, duck_hunt_overlay.TARGET_RADIUS_PX)

    margin = duck_hunt_overlay.TARGET_RADIUS_PX + 30
    assert margin <= x <= 640 - margin
    assert margin <= y <= 480 - margin


def test_on_message_updates_backend_cache():
    # Incoming events update the cached score and message
    duck_hunt_overlay.backend_score = 0
    duck_hunt_overlay.backend_msg = ""

    duck_hunt_overlay.on_message({"message": "Hit detected", "score": 11})

    assert duck_hunt_overlay.backend_score == 11
    assert duck_hunt_overlay.backend_msg == "Hit detected"
