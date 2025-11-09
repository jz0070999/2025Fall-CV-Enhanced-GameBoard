"""Main scripts to run face landmarker."""

import argparse
import sys
import time
from tkinter import LEFT

import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.framework.formats import landmark_pb2
import numpy as np

from backbone.utils.capture_util import get_video_capture_api

# Landmark indices
LEFT_EYE_OUTER, LEFT_EYE_INNER = 33, 133
RIGHT_EYE_INNER, RIGHT_EYE_OUTER = 362, 263
# Iris landmark groups

# When Google added the extra iris landmarks, they restructured the numbering of landmarks 
# Originally, GitHub examples were written when the iris landmarks were numbered like this 
# LEFT_IRIS = [469, 470, 471, 472, 473]
# RIGHT_IRIS = [474, 475, 476, 477, 478]
# Google later shifted them down by 1 in the refined landmark model 
# LEFT_IRIS = [468, 469, 470, 471, 472]
# RIGHT_IRIS = [473, 474, 475, 476, 477

# eyelid for verticle ratio
# standard FaceMesh indices commonly used for lids
LEFT_EYE_TOP, LEFT_EYE_BOTTOM = 159, 145
RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM = 386, 374

LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Global variables to calculate FPS
COUNTER, FPS = 0, 0
START_TIME = time.time()
DETECTION_RESULT = None

# Helper functions 
def convert_to_pixels(landmark, width, height):
    """Convert normalized landmark coordinates to pixel coordinates."""
    pixel_coordinates = (int(landmark.x * width), int(landmark.y * height))
    return pixel_coordinates

def average_point(points):
    """Find the average center of multiple (x, y) points."""
    array = np.array(points, dtype=np.float32)
    mean_point = np.mean(array, axis=0).astype(int)
    return tuple(mean_point)

# Smooth out the dot movement 
def smooth_point(prev_point, new_point, alpha=0.2):
    """Smooth out the movement of a point."""
    # If this is the first frame, there is nothing to smooth yet 
    if prev_point is None: 
        initial_point = np.array(new_point, dtype=np.float32)
        return initial_point
    
    # alpha is how much of the new point we keep 
    # Using NumPy lets us do the math for x and y together 
    smooth_value = (1 - alpha) * np.array(prev_point, np.float32) + alpha * np.array(new_point, np.float32)
    return smooth_value 


def ensure_vertical_order(top_point, bottom_point):
    """Keep the visually upper point first for vertical ratio."""
    if top_point[1] <= bottom_point[1]:
        return top_point, bottom_point
    return bottom_point, top_point

# Crosshair drawing concept adapted from the following url:
# https://www.youtube.com/watch?v=3OoRaShV668
# Note that the YouTube tutorial (this one above with the red crosshair overlay ^) was not written for 
# MediaPipe, it only uses OpenCV with manual facial landmarks
# What the video shows: how to draw a red crosshair overlay with cv2.line/cv2.circle on a live frame. It does NOT 
# do pupil/iris detection or compute gaze ratio.
def draw_crosshair(image, center=None, size=20, gap=10, color=(0,0,255), thickness=2):
    height, width = image.shape[:2]
    if center is None:
        center = (width //2, height //2)
    x, y = int(center[0]), int(center[1])

    #Draw horizontal line
    cv2.line(image, (x - size - gap, y), (x - gap, y), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x + gap, y), (x + size + gap, y), color, thickness, cv2.LINE_AA)

    # Draw verticle lines
    cv2.line(image, (x, y - size - gap), (x, y - gap), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x, y + gap), (x, y + size + gap), color, thickness, cv2.LINE_AA)

    # center dot
    cv2.circle(image, (x, y), 2, color, -1, cv2.LINE_AA)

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

def run(model: str, num_faces: int,
        min_face_detection_confidence: float,
        min_face_presence_confidence: float, min_tracking_confidence: float,
        camera_id: int, width: int, height: int) -> None:
    """Continuously run inference on images acquired from the camera."""

    smoothed_left_iris = None
    smoothed_right_iris = None

    # x as a placeholder value for eye calibration
    min_x, max_x = 1.0, 0.0  
    # y as a placeholder value for eye calibration
    min_y, max_y = 1.0, 0.0
    smoothed_cursor = None
    # MARGIN is padding around the window edges to keep the crosshair visible
    MARGIN = 24

    cap = cv2.VideoCapture(camera_id, apiPreference=get_video_capture_api())
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    row_size = 50  # pixels
    left_margin = 24  # pixels
    text_color = (0, 0, 0)  # black
    font_size = 1
    font_thickness = 1
    fps_avg_frame_count = 10

    label_background_color = (255, 255, 255)
    label_padding_width = 1500

    def save_result(result,
                    unused_output_image, timestamp_ms: int) -> None:
        global FPS, COUNTER, START_TIME, DETECTION_RESULT

        if COUNTER % fps_avg_frame_count == 0:
            FPS = fps_avg_frame_count / (time.time() - START_TIME)
            START_TIME = time.time()

        DETECTION_RESULT = result
        COUNTER += 1

    base_options = python.BaseOptions(model_asset_path=model)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_faces=num_faces,
        min_face_detection_confidence=min_face_detection_confidence,
        min_face_presence_confidence=min_face_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
        output_face_blendshapes=True,
        result_callback=save_result)
    detector = vision.FaceLandmarker.create_from_options(options)

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            sys.exit('ERROR: Unable to read from webcam. Please verify your webcam settings.')

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        detector.detect_async(mp_image, time.time_ns() // 1_000_000)

        fps_text = 'FPS = {:.1f}'.format(FPS)
        text_location = (left_margin, row_size)
        current_frame = frame
        cv2.putText(current_frame, fps_text, text_location,
                    cv2.FONT_HERSHEY_DUPLEX,
                    font_size, text_color, font_thickness, cv2.LINE_AA)

        if DETECTION_RESULT:
            for face_landmarks in DETECTION_RESULT.face_landmarks:
                face_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
                face_landmarks_proto.landmark.extend([
                    landmark_pb2.NormalizedLandmark(x=landmark.x,
                                                    y=landmark.y,
                                                    z=landmark.z)
                    for landmark in face_landmarks
                ])
                face = list(face_landmarks_proto.landmark)

                left_eye_outer = convert_to_pixels(face[LEFT_EYE_OUTER], width, height)
                left_eye_inner = convert_to_pixels(face[LEFT_EYE_INNER], width, height)
                right_eye_inner = convert_to_pixels(face[RIGHT_EYE_INNER], width, height)
                right_eye_outer = convert_to_pixels(face[RIGHT_EYE_OUTER], width, height)

                left_iris_points = [convert_to_pixels(face[i], width, height) for i in LEFT_IRIS]
                right_iris_points = [convert_to_pixels(face[i], width, height) for i in RIGHT_IRIS]
                left_iris_center = average_point(left_iris_points)
                right_iris_center = average_point(right_iris_points)

                # Use iris rim points for vertical gaze - they stay fixed relative to the eyeball
                # so the ratio changes when you look down (unlike eyelids which move with the eye)
                left_iris_top = convert_to_pixels(face[LEFT_IRIS[2]], width, height)  # index 470
                left_iris_bottom = convert_to_pixels(face[LEFT_IRIS[4]], width, height)  # index 472
                right_iris_top = convert_to_pixels(face[RIGHT_IRIS[2]], width, height)  # index 475
                right_iris_bottom = convert_to_pixels(face[RIGHT_IRIS[4]], width, height)  # index 477
                left_iris_top, left_iris_bottom = ensure_vertical_order(left_iris_top, left_iris_bottom)
                right_iris_top, right_iris_bottom = ensure_vertical_order(right_iris_top, right_iris_bottom)

                smoothed_left_iris = smooth_point(smoothed_left_iris, left_iris_center)
                smoothed_right_iris = smooth_point(smoothed_right_iris, right_iris_center)

                cv2.circle(frame, tuple(np.int32(smoothed_left_iris)), 3, (0, 255, 255), -1)
                cv2.circle(frame, tuple(np.int32(smoothed_right_iris)), 3, (0, 255, 255), -1)

                cv2.line(frame, left_eye_outer, left_eye_inner, (100, 200, 255), 1)
                cv2.line(frame, right_eye_inner, right_eye_outer, (100, 200, 255), 1)

                # Measure each eye separately
                # You reverse the right eye points because the landmarks are mirrored on your face
                # If you did not reverse them, the right eye's "gaze direction" would be backwards 
                left_eye_horizontal_ratio = get_ratio_between_points(smoothed_left_iris, left_eye_outer, left_eye_inner)
                right_eye_horizontal_ratio = get_ratio_between_points(smoothed_right_iris, right_eye_inner, right_eye_outer)
                left_eye_vertical_ratio = get_ratio_between_points(tuple(np.int32(smoothed_left_iris)), left_iris_top, left_iris_bottom)
                right_eye_vertical_ratio = get_ratio_between_points(tuple(np.int32(smoothed_right_iris)), right_iris_top, right_iris_bottom)
                
                # Combine both eyes into one overall average
                gaze_ratio_x = (left_eye_horizontal_ratio + right_eye_horizontal_ratio) / 2.0
                gaze_ratio_y = (left_eye_vertical_ratio + right_eye_vertical_ratio) / 2.0
                
                min_x = min(min_x, gaze_ratio_x)
                max_x = max(max_x, gaze_ratio_x)
                min_y = min(min_y, gaze_ratio_y)
                max_y = max(max_y, gaze_ratio_y)

                # Normalize the gaze ratios to be between 0 and 1 based on learned min/max
                norm_x = (gaze_ratio_x - min_x) / (max_x - min_x + 1e-6)
                norm_y = (gaze_ratio_y - min_y) / (max_y - min_y + 1e-6)
                norm_x = float(np.clip(norm_x, 0.0, 1.0))
                norm_y = float(np.clip(norm_y, 0.0, 1.0))

                # map to pixels with a small edge margin
                crosshair_x = int(norm_x * (width  - 2 * MARGIN) + MARGIN)
                crosshair_y = int(norm_y * (height - 2 * MARGIN) + MARGIN)

                # (optional) smooth the crosshair for steadier motion
                cursor_s = smooth_point(smoothed_cursor, (crosshair_x, crosshair_y), alpha=0.2)
                cx, cy = (crosshair_x, crosshair_y) if cursor_s is None else tuple(np.int32(cursor_s))

            
                # draw the red crosshair on the screen
                draw_crosshair(frame, center=(crosshair_x, crosshair_y), size=24, gap=10, color=(0, 0, 255), thickness=2)
                cv2.putText(frame, f"gx={gaze_ratio_x:.2f} gy={gaze_ratio_y:.2f}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 255, 30), 2)
                cv2.putText(frame, f"minX={min_x:.2f} maxX={max_x:.2f}  minY={min_y:.2f} maxY={max_y:.2f}", (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 255, 30), 2)

        current_frame = cv2.copyMakeBorder(current_frame, 0, 0, 0,
                                           label_padding_width,
                                           cv2.BORDER_CONSTANT, None,
                                           label_background_color)

        if DETECTION_RESULT:
            legend_x = current_frame.shape[1] - label_padding_width + 20
            legend_y = 30
            bar_max_width = label_padding_width - 40
            bar_height = 8
            gap_between_bars = 5
            text_gap = 5

            face_blendshapes = DETECTION_RESULT.face_blendshapes

            if face_blendshapes:
                for category in face_blendshapes[0]:
                    category_name = category.category_name
                    score = round(category.score, 2)

                    text = '{} ({:.2f})'.format(category_name, score)
                    (text_width, _), _ = cv2.getTextSize(text,
                                                         cv2.FONT_HERSHEY_SIMPLEX,
                                                         0.4, 1)

                    cv2.putText(current_frame, text,
                                (legend_x, legend_y + (bar_height // 2) + 5),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.4,
                                (0, 0, 0),
                                1,
                                cv2.LINE_AA)

                    bar_width = int(bar_max_width * score)

                    cv2.rectangle(current_frame,
                                  (legend_x + text_width + text_gap, legend_y),
                                  (legend_x + text_width + text_gap + bar_width,
                                   legend_y + bar_height),
                                  (0, 255, 0),
                                  -1)

                    legend_y += bar_height + gap_between_bars

        cv2.imshow('face_landmarker', current_frame)

        if cv2.waitKey(1) == 27:
            break

    detector.close()
    cap.release()
    cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '--model',
        help='Name of face landmarker model.',
        required=False,
        default='face_landmarker.task')
    parser.add_argument(
        '--numFaces',
        help='Max number of faces that can be detected by the landmarker.',
        required=False,
        default=1)
    parser.add_argument(
        '--minFaceDetectionConfidence',
        help='The minimum confidence score for face detection to be considered '
             'successful.',
        required=False,
        default=0.5)
    parser.add_argument(
        '--minFacePresenceConfidence',
        help='The minimum confidence score of face presence score in the face '
             'landmark detection.',
        required=False,
        default=0.5)
    parser.add_argument(
        '--minTrackingConfidence',
        help='The minimum confidence score for the face tracking to be '
             'considered successful.',
        required=False,
        default=0.5)
    # Finding the camera ID can be very reliant on platform-dependent methods.
    # One common approach is to use the fact that camera IDs are usually indexed sequentially by the OS, starting from 0.
    # Here, we use OpenCV and create a VideoCapture object for each potential ID with 'cap = cv2.VideoCapture(i)'.
    # If 'cap' is None or not 'cap.isOpened()', it indicates the camera ID is not available.
    parser.add_argument(
        '--cameraId', help='Id of camera.', required=False, default=0)
    parser.add_argument(
        '--frameWidth',
        help='Width of frame to capture from camera.',
        required=False,
        default=1280)
    parser.add_argument(
        '--frameHeight',
        help='Height of frame to capture from camera.',
        required=False,
        default=960)
    args = parser.parse_args()

    run(args.model, int(args.numFaces), args.minFaceDetectionConfidence,
        args.minFacePresenceConfidence, args.minTrackingConfidence,
        int(args.cameraId), args.frameWidth, args.frameHeight)


if __name__ == '__main__':
    main()