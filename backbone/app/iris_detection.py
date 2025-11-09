import mediapipe as mp
from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np

"""
Eye tracking implementation using MediaPipe FaceMesh with iris landmark refinement.
Adapted from MediaPipe documentation and community examples (iris indices 468-477).

Uses Face Mesh to detect 468 facial landmarks + iris refinement for gaze estimation.
Tracks iris position relative to eye corners to compute normalized gaze coordinates (0-1).
Runtime calibration expands min/max ranges as the user looks around.
Smoothing (exponential moving average) reduces jitter from frame-to-frame variations.

References:
- https://www.youtube.com/watch?v=oXlwWbU8l2o
- https://www.youtube.com/watch?v=SHdvmbmjTTA
"""

min_x, max_x = 0.0, 1.0
min_y, max_y = 0.0, 1.0
# MARGIN is padding around the window edges to keep the crosshair visible
MARGIN = 24

# MediaPipe Face Mesh model (468 facial landmarks and iris)
mp_face_mesh = mp.solutions.face_mesh
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# Initialize Face Mesh detector
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    # enables iris tracking
    refine_landmarks=True,
    # When MediaPipe detects a face, it assigns a
    # confidence score between 0 and 1.0, where 1.0 means
    # it is very sure a face is present.
    # 0 means no face detected.
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# Initialize Face Detection (to retrieve per-frame face confidence)
face_detector = mp_face_detection.FaceDetection(
    model_selection=0, min_detection_confidence=0.5
)

# Landmark indices
LEFT_EYE_OUTER, LEFT_EYE_INNER = 33, 133
RIGHT_EYE_INNER, RIGHT_EYE_OUTER = 362, 263
LEFT_EYE_TOP, LEFT_EYE_BOTTOM = 159, 145
RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM = 386, 374
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]


@dataclass
class GazeEstimationState:
    cal_min_x: float = 0.0
    cal_max_x: float = 1.0
    cal_min_y: float = 0.0
    cal_max_y: float = 1.0
    smoothed_left_iris: Optional[np.ndarray] = None
    smoothed_right_iris: Optional[np.ndarray] = None
    smoothed_cursor: Optional[np.ndarray] = None


@dataclass
class GazeEstimationResult:
    norm_x: float
    norm_y: float
    face_confidence: float
    cursor: Tuple[int, int]
    left_iris: Tuple[int, int]
    right_iris: Tuple[int, int]
    left_eye_outer: Tuple[int, int]
    left_eye_inner: Tuple[int, int]
    right_eye_inner: Tuple[int, int]
    right_eye_outer: Tuple[int, int]

def clamp(value, min_value, max_value):
    """Clamp a value between a minimum and maximum."""
    return max(min_value, min(value, max_value))

def convert_to_pixels(landmark, width, height):
    """Convert normalized landmark coordinates to pixel coordinates."""
    pixel_coordinates = (int(landmark.x * width), int(landmark.y * height))
    return pixel_coordinates

def average_point(points):
    """Find the average center of multiple (x, y) points."""
    array = np.array(points, dtype=np.float32)
    mean_point = np.mean(array, axis=0).astype(int)
    return tuple(mean_point)

def smooth_point(prev_point, new_point, alpha=0.2):
    """Smooth out the movement of a point."""
    # If this is the first frame, there is nothing to smooth yet
    if prev_point is None:
        initial_point = np.array(new_point, dtype=np.float32)
        return initial_point

    # alpha is how much of the new point we keep
    # Using NumPy lets us do the math for x and y together
    smooth_value = (1 - alpha) * np.array(prev_point, np.float32) + alpha * np.array(
        new_point, np.float32
    )
    return smooth_value


def ensure_vertical_order(top_point, bottom_point):
    """Keep the visually upper point first for vertical ratio."""
    if top_point[1] <= bottom_point[1]:
        return top_point, bottom_point
    return bottom_point, top_point



def draw_crosshair(image, center=None, size=20, gap=10, color=(0, 0, 255), thickness=2):
    """Draw a crosshair overlay on the given BGR image.

    Adapted from https://www.youtube.com/watch?v=3OoRaShV668.

    This function draws a visual crosshair using OpenCV primitives and does
    not perform any iris or gaze detection—the original tutorial demonstrates
    how to draw a red crosshair overlay on a live frame using cv2.line and
    cv2.circle but it does not compute gaze ratios or use MediaPipe landmarks.

    Parameters
    ----------
    image : numpy.ndarray
        BGR image (height, width, 3) to draw on. The image is modified in-place.
    center : tuple[int, int] | None
        Optional (x, y) center of the crosshair in pixels. If None the image
        center will be used.
    size : int
        Length in pixels of each crosshair arm (not including the central gap).
    gap : int
        Number of pixels between the center dot and the start of each arm.
    color : tuple[int, int, int]
        BGR color used for lines and center dot (default is red: (0, 0, 255)).
    thickness : int
        Line thickness in pixels.
    """

    height, width = image.shape[:2]
    if center is None:
        center = (width // 2, height // 2)
    x, y = int(center[0]), int(center[1])

    # Draw horizontal line
    cv2.line(image, (x - size - gap, y), (x - gap, y), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x + gap, y), (x + size + gap, y), color, thickness, cv2.LINE_AA)

    # Draw verticle lines
    cv2.line(image, (x, y - size - gap), (x, y - gap), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x, y + gap), (x, y + size + gap), color, thickness, cv2.LINE_AA)

    # center dot
    cv2.circle(image, (x, y), 2, color, -1, cv2.LINE_AA)


def draw_gaze_rays_2d(
    frame,
    left_eye_outer,
    left_eye_inner,
    right_eye_inner,
    right_eye_outer,
    left_iris_center,
    right_iris_center,
    length=140,
    color=(0, 255, 255),
    thickness=2,
):
    # eye centers: left-center, right-center, midpoint of the corners
    Lc = (
        (left_eye_outer[0] + left_eye_inner[0]) // 2,
        (left_eye_outer[1] + left_eye_inner[1]) // 2,
    )
    Rc = (
        (right_eye_outer[0] + right_eye_inner[0]) // 2,
        (right_eye_outer[1] + right_eye_inner[1]) // 2,
    )

    # per-eye 2D direction (iris - center of eye)
    Ld = np.array(
        [left_iris_center[0] - Lc[0], left_iris_center[1] - Lc[1]], dtype=np.float32
    )
    Rd = np.array(
        [right_iris_center[0] - Rc[0], right_iris_center[1] - Rc[1]], dtype=np.float32
    )

    # normalize the direction of each eye
    # Normalization in computer vision means making the vector have
    # a length of 1, so you keep the direction but remove the magnitude
    for d in (Ld, Rd):
        # Find how long the vector is (its magnitude or norm)
        n = np.linalg.norm(d)
        if n > 0.000001:
            # Divide by its length to make the length = 1
            d[:] = d / n
        else:
            # If the vector is basically zero (no eye movement is detected) skip
            return

    # Combine both eyes' directions into one average direction
    # D = average direction of both eyes (left + right)
    D = (Ld + Rd) * 0.5

    # Make sure that this new average direction also has length = 1
    n = np.linalg.norm(D)
    if n <= 0.000001:
        return
    D /= n  # make it a unit vector again

    # Find the midpoint between both eyes
    O = ((Lc[0] + Rc[0]) // 2, (Lc[1] + Rc[1]) // 2)

    # Calculate the endpoints of the gaze line
    # Think of this like drawing a laser beam
    # One point slightly behind the eye P0
    # One point far in front of the eye P1
    P0 = (int(O[0] - D[0] * 0.35 * length), int(O[1] - D[1] * 0.35 * length))
    P1 = (int(O[0] + D[0] * length), int(O[1] + D[1] * length))

    # Draw the gaze line on the frame
    cv2.line(frame, P0, O, color, 1)  # short line behind the eyes
    # small white dot at the center
    cv2.circle(frame, O, 3, (255, 255, 255), -1)
    # long line showing where the user is looking
    cv2.line(frame, O, P1, color, thickness)


# Figure out how far the iris is between the two corners of the eye


def get_ratio_between_points(iris_center, corner_a, corner_b):
    # Convert the points into NumPy arrays for easier math
    iris_center = np.array(iris_center, np.float32)
    corner_a = np.array(corner_a, np.float32)
    corner_b = np.array(corner_b, np.float32)
    # Make a line from corner_a to corner_b
    line = corner_b - corner_a

    # Find where the iris sits along that lone (value between 0 an 1)
    # 0 means it's at corner_a, 1 means it's at corner_b
    # np.dot() is basically multiplying and adding coordinates to find projection
    ratio = np.dot(iris_center - corner_a, line) / (np.dot(line, line) + 1e-6)

    # store the value in a variable, keep the value between 0 and 1
    ratio = np.clip(ratio, 0.0, 1.0)

    return float(ratio)


def estimate_gaze_from_frame(
    frame: np.ndarray,
    state: Optional[GazeEstimationState] = None,
    smoothing_alpha: float = 0.2,
) -> tuple[Optional[GazeEstimationResult], float, GazeEstimationState]:
    """Analyze a single BGR frame and return gaze estimation details."""
    if state is None:
        state = GazeEstimationState()

    height, width = frame.shape[:2]
    if height == 0 or width == 0:
        return None, 0.0, state

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results_fd = face_detector.process(rgb)
    results_mesh = face_mesh.process(rgb)

    face_conf = 0.0
    if results_fd and results_fd.detections:
        face_conf = float(max(d.score[0] for d in results_fd.detections))

    if not results_mesh or not results_mesh.multi_face_landmarks:
        return None, face_conf, state

    face_landmarks = results_mesh.multi_face_landmarks[0].landmark

    left_eye_outer = convert_to_pixels(face_landmarks[LEFT_EYE_OUTER], width, height)
    left_eye_inner = convert_to_pixels(face_landmarks[LEFT_EYE_INNER], width, height)
    right_eye_inner = convert_to_pixels(face_landmarks[RIGHT_EYE_INNER], width, height)
    right_eye_outer = convert_to_pixels(face_landmarks[RIGHT_EYE_OUTER], width, height)

    left_eye_top = convert_to_pixels(face_landmarks[LEFT_EYE_TOP], width, height)
    left_eye_bottom = convert_to_pixels(face_landmarks[LEFT_EYE_BOTTOM], width, height)
    right_eye_top = convert_to_pixels(face_landmarks[RIGHT_EYE_TOP], width, height)
    right_eye_bottom = convert_to_pixels(
        face_landmarks[RIGHT_EYE_BOTTOM], width, height
    )

    left_eye_top, left_eye_bottom = ensure_vertical_order(left_eye_top, left_eye_bottom)
    right_eye_top, right_eye_bottom = ensure_vertical_order(
        right_eye_top, right_eye_bottom
    )

    left_iris_points = [
        convert_to_pixels(face_landmarks[i], width, height) for i in LEFT_IRIS
    ]
    right_iris_points = [
        convert_to_pixels(face_landmarks[i], width, height) for i in RIGHT_IRIS
    ]

    left_iris_center = average_point(left_iris_points)
    right_iris_center = average_point(right_iris_points)

    state.smoothed_left_iris = smooth_point(state.smoothed_left_iris, left_iris_center)
    state.smoothed_right_iris = smooth_point(
        state.smoothed_right_iris, right_iris_center
    )

    left_iris_smoothed = (
        state.smoothed_left_iris
        if state.smoothed_left_iris is not None
        else np.array(left_iris_center, dtype=np.float32)
    )
    right_iris_smoothed = (
        state.smoothed_right_iris
        if state.smoothed_right_iris is not None
        else np.array(right_iris_center, dtype=np.float32)
    )

    left_eye_horizontal_ratio = get_ratio_between_points(
        left_iris_smoothed, left_eye_outer, left_eye_inner
    )
    right_eye_horizontal_ratio = get_ratio_between_points(
        right_iris_smoothed, right_eye_inner, right_eye_outer
    )
    left_eye_vertical_ratio = get_ratio_between_points(
        left_iris_smoothed, left_eye_top, left_eye_bottom
    )
    right_eye_vertical_ratio = get_ratio_between_points(
        right_iris_smoothed, right_eye_top, right_eye_bottom
    )

    gaze_ratio_x = (left_eye_horizontal_ratio + right_eye_horizontal_ratio) / 2.0
    gaze_ratio_y = (left_eye_vertical_ratio + right_eye_vertical_ratio) / 2.0

    state.cal_min_x = min(state.cal_min_x, gaze_ratio_x)
    state.cal_max_x = max(state.cal_max_x, gaze_ratio_x)
    state.cal_min_y = min(state.cal_min_y, gaze_ratio_y)
    state.cal_max_y = max(state.cal_max_y, gaze_ratio_y)

    norm_x = float(
        np.clip(
            (gaze_ratio_x - state.cal_min_x)
            / (state.cal_max_x - state.cal_min_x + 1e-6),
            0.0,
            1.0,
        )
    )
    norm_y = float(
        np.clip(
            (gaze_ratio_y - state.cal_min_y)
            / (state.cal_max_y - state.cal_min_y + 1e-6),
            0.0,
            1.0,
        )
    )

    crosshair_x = int(norm_x * (width - 2 * MARGIN) + MARGIN)
    crosshair_y = int(norm_y * (height - 2 * MARGIN) + MARGIN)

    state.smoothed_cursor = smooth_point(
        state.smoothed_cursor, (crosshair_x, crosshair_y), alpha=smoothing_alpha
    )

    if state.smoothed_cursor is not None:
        cursor_array = state.smoothed_cursor
    else:
        cursor_array = np.array((crosshair_x, crosshair_y), dtype=np.float32)

    cursor_display = (int(cursor_array[0]), int(cursor_array[1]))
    stabilized_x = clamp(cursor_display[0] / width, 0.0, 1.0)
    stabilized_y = clamp(cursor_display[1] / height, 0.0, 1.0)

    left_iris_for_draw = tuple(
        int(v)
        for v in (
            state.smoothed_left_iris
            if state.smoothed_left_iris is not None
            else np.array(left_iris_center, dtype=np.float32)
        )
    )
    right_iris_for_draw = tuple(
        int(v)
        for v in (
            state.smoothed_right_iris
            if state.smoothed_right_iris is not None
            else np.array(right_iris_center, dtype=np.float32)
        )
    )

    result = GazeEstimationResult(
        norm_x=stabilized_x,
        norm_y=stabilized_y,
        face_confidence=face_conf,
        cursor=cursor_display,
        left_iris=left_iris_for_draw,
        right_iris=right_iris_for_draw,
        left_eye_outer=left_eye_outer,
        left_eye_inner=left_eye_inner,
        right_eye_inner=right_eye_inner,
        right_eye_outer=right_eye_outer,
    )

    return result, face_conf, state


def detect(
    image_bytes: bytes,
    state: Optional[GazeEstimationState] = None,
) -> tuple[float, float, float]:
    """Perform iris detection and gaze estimation from encoded image bytes."""
    array = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Unable to decode image bytes")

    result, _face_conf, _ = estimate_gaze_from_frame(frame, state)

    if result is None:
        raise ValueError("No face detected")

    return result.norm_x, result.norm_y, result.face_confidence


def detect_with_landmarks(
    image_bytes: bytes,
    state: Optional[GazeEstimationState] = None,
) -> Optional[GazeEstimationResult]:
    """Perform iris detection and return full result including landmarks."""
    array = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if frame is None:
        return None

    result, _face_conf, _ = estimate_gaze_from_frame(frame, state)
    return result


cv2.destroyAllWindows()
