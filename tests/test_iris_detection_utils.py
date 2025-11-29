import numpy as np
import pytest

pytest.importorskip("mediapipe")
pytest.importorskip("cv2")

from backbone.app import iris_detection


def test_average_point_returns_integer_center():
    # Average point should match the center of the provided coordinates
    point = iris_detection.average_point([(0, 0), (2, 2), (4, 4), (4, 0)])
    assert point == (2, 1)


def test_smooth_point_initializes_from_none():
    # First smoothing call should just return the given point
    smoothed = iris_detection.smooth_point(None, (10, 20))
    assert np.allclose(smoothed, np.array([10.0, 20.0]))


def test_get_ratio_between_points_clamps_outside_range():
    # Ratios beyond the endpoints should clamp to 0 or 1
    ratio_low = iris_detection.get_ratio_between_points((-5, 0), (0, 0), (10, 0))
    ratio_high = iris_detection.get_ratio_between_points((15, 0), (0, 0), (10, 0))

    assert ratio_low == 0.0
    assert ratio_high == 1.0


def test_ensure_vertical_order_swaps_points_when_needed():
    # Top/bottom inputs should always come back in the correct order
    top, bottom = iris_detection.ensure_vertical_order((0, 10), (0, 5))
    assert top[1] <= bottom[1]


def test_clamp_constrains_values_outside_bounds():
    # Clamp should hold values inside the provided min/max
    assert iris_detection.clamp(-1, 0, 1) == 0
    assert iris_detection.clamp(2, 0, 1) == 1
    assert iris_detection.clamp(0.5, 0, 1) == 0.5


def test_convert_to_pixels_scales_by_frame_size():
    # Normalized landmarks should convert to integer pixels
    class Landmark:
        def __init__(self, x, y):
            self.x = x
            self.y = y

    landmark = Landmark(0.25, 0.6)
    assert iris_detection.convert_to_pixels(landmark, 200, 100) == (50, 60)
