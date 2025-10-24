# Eye Tracking using MediaPipe and OpenCV
import mediapipe as mp
import os

from . import gaze_producer
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import text
from mediapipe.tasks.python import audio
import cv2
import numpy as np
import time

# NOTE: This implementation is adapted from examples found in the MediaPipe FaceMesh documentation
# and various GitHub repositories (e.g. original iris-tracking demos). I modified the iris landmark
# indices (468-477) to match the current refined landmark model.

# Based on GitHub demos (e.g. FaceMesh iris examples) and tutorials:
# https://www.youtube.com/watch?v=oXlwWbU8l2o

# YouTube video below shows to extract iris landmarks and draw them
# https://www.youtube.com/watch?v=SHdvmbmjTTA

# Optional: print library versions for debugging
# print(f"Mediapipe version: {mp.__version__}")
# print(f"OpenCV version: {cv2.__version__}")

# runtime calibration and smoothing state
# tracks live calibration values and smoothed gaze data while the program runs
# smoothing reduces jitter caused by small frame-to-frame variations in iris tracking

# Program uses Media Pipe's Face Mesh Model
# Face Mesh Model looks at your web camera feed and assigns 
# 468 landmarks on the face, some of the landmark indices are around the eyes
# which is what we are interested in for eye tracking
# specifically 468-477 mark your pupil area

# Media Pipe gives you the iris center (x, y) inside the web camera image -- eye data 
# When you look all the way to the left, x = 0
# When you look all the way to the right, x = 1
# x as a placeholder value for eye calibration
min_x, max_x = 0.0, 1.0
# y as a placeholder value for eye calibration
# 
min_y, max_y = 0.0, 1.0
smoothed_cursor = None
# MARGIN is padding around the window edges to keep the crosshair visible
MARGIN = 24



# MediaPipe Face Mesh model (468 facial landmarks and iris)
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles
# Add MediaPipe Face Detection for per-frame confidence
mp_face_detection = mp.solutions.face_detection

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
    min_tracking_confidence=0.5
)

# Initialize Face Detection (to retrieve per-frame face confidence)
face_detector = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.5
)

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


# Helper functions 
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

def draw_gaze_rays_2d(
        frame, left_eye_outer, left_eye_inner, 
        right_eye_inner, right_eye_outer,
        left_iris_center, right_iris_center, 
        length=140, color =(0, 255, 255), thickness=2):
    # eye centers: left-center, right-center, midpoint of the corners
    Lc = ((left_eye_outer[0] + left_eye_inner[0]) // 2, (left_eye_outer[1] + left_eye_inner[1]) // 2)
    Rc = ((right_eye_outer[0] + right_eye_inner[0]) // 2, (right_eye_outer[1] + right_eye_inner[1]) // 2)
  
    # per-eye 2D direction (iris - center of eye)
    Ld = np.array([left_iris_center[0] - Lc[0], left_iris_center[1] - Lc[1]], dtype=np.float32)
    Rd = np.array([right_iris_center[0] - Rc[0], right_iris_center[1] - Rc[1]], dtype=np.float32)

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
    D /= n # make it a unit vector again 

    # Find the midpoint between both eyes
    O = ((Lc[0] + Rc[0]) // 2, (Lc[1] + Rc[1]) // 2)

    # Calculate the endpoints of the gaze line 
    # Think of this like drawing a laser beam 
    # One point slightly behind the eye P0
    # One point far in front of the eye P1
    P0 = (int(O[0] - D[0] * 0.35 * length), int(O[1] - D[1] * 0.35 * length))
    P1 = (int(O[0] + D[0] * length), int(O[1] + D[1] * length))

    # Draw the gaze line on the frame
    cv2.line(frame, P0, O, color, 1) #short line behind the eyes
    cv2.circle(frame, O, 3, (255, 255, 255), -1) # small white dot at the center
    cv2.line(frame, O, P1, color, thickness) # long line showing where the user is looking

# start capturing webcam frames 
capture = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

# Flipping the visual output horizontally 
MIRROR_VIEW = True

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

# Main loop 
smoothed_left_iris = None
smoothed_right_iris = None

while True:
    frame_captured, frame = capture.read()
    if not frame_captured:
        print("Error: Unable to capture video")
        break

    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Run Face Detection for confidence and Face Mesh for landmarks
    results_fd = face_detector.process(rgb)
    results = face_mesh.process(rgb)
    # Derive a face confidence value (0.0–1.0); use the highest detection score if multiple
    face_conf = 0.0
    if results_fd and results_fd.detections:
        face_conf = float(max(d.score[0] for d in results_fd.detections))

    if results.multi_face_landmarks:
        face = results.multi_face_landmarks[0].landmark 

        # Get eye corner coordinates
        left_eye_outer = convert_to_pixels(face[LEFT_EYE_OUTER], width, height)
        left_eye_inner = convert_to_pixels(face[LEFT_EYE_INNER], width, height)
        right_eye_inner = convert_to_pixels(face[RIGHT_EYE_INNER], width, height)
        right_eye_outer = convert_to_pixels(face[RIGHT_EYE_OUTER], width, height)

        # Get iris coordinates
        left_iris_points = [convert_to_pixels(face[i], width, height) for i in LEFT_IRIS]
        right_iris_points = [convert_to_pixels(face[i], width, height) for i in RIGHT_IRIS]
        left_iris_center = average_point(left_iris_points)
        right_iris_center = average_point(right_iris_points)

        # eyelid points for verticle ratio
        left_eye_top = convert_to_pixels(face[LEFT_EYE_TOP], width, height)
        left_eye_bottom = convert_to_pixels(face[LEFT_EYE_BOTTOM], width, height)
        right_eye_top = convert_to_pixels(face[RIGHT_EYE_TOP], width, height)
        right_eye_bottom = convert_to_pixels(face[RIGHT_EYE_BOTTOM], width, height)
        left_eye_top, left_eye_bottom = ensure_vertical_order(left_eye_top, left_eye_bottom)
        right_eye_top, right_eye_bottom = ensure_vertical_order(right_eye_top, right_eye_bottom)

        # Smooth out the iris movement
        smoothed_left_iris = smooth_point(smoothed_left_iris, left_iris_center)
        smoothed_right_iris = smooth_point(smoothed_right_iris, right_iris_center)

        # Draw iris dots
        cv2.circle(frame, tuple(np.int32(smoothed_left_iris)), 3, (0, 255, 255), -1)
        cv2.circle(frame, tuple(np.int32(smoothed_right_iris)), 3, (0, 255, 255), -1)

        # Draw eye corners 
        cv2.line(frame, left_eye_outer, left_eye_inner, (100, 200, 255), 1)
        cv2.line(frame, right_eye_inner, right_eye_outer, (100, 200, 255), 1)

        draw_gaze_rays_2d(
            frame, left_eye_outer, left_eye_inner, 
            right_eye_inner, right_eye_outer, 
            tuple(np.int32(smoothed_left_iris)), 
            tuple(np.int32(smoothed_right_iris)), 
            length=140
        )

    
        # Measure each eye separately
        # You reverse the right eye points because the landmarks are mirrored on your face
        # If you did not reverse them, the right eye's "gaze direction" would be backwards 
        left_eye_horizontal_ratio = get_ratio_between_points(smoothed_left_iris, left_eye_outer, left_eye_inner)
        right_eye_horizontal_ratio = get_ratio_between_points(smoothed_right_iris, right_eye_inner, right_eye_outer)
        left_eye_vertical_ratio  = get_ratio_between_points(smoothed_left_iris,  left_eye_top,  left_eye_bottom)
        right_eye_vertical_ratio = get_ratio_between_points(smoothed_right_iris, right_eye_top, right_eye_bottom)
        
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

        # Smooth out the crosshair movement
        cursor_s = smooth_point(smoothed_cursor, (crosshair_x, crosshair_y), alpha=0.2)
        smoothed_cursor = cursor_s  # Update the global smoothed_cursor so file writer can use it
        cx, cy = (tuple(np.int32(cursor_s)) if cursor_s is not None else (crosshair_x, crosshair_y))

        # draw red crosshair in the middle of where the player is looking
        draw_crosshair(frame, (crosshair_x, crosshair_y), 24, 10, (0, 0, 255), 2)

        # Show face detection confidence on screen
        cv2.putText(frame, f"face conf = {face_conf:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        # show gaze ratios on the screen
        text1 = f"gx = {gaze_ratio_x:.2f} gy = {gaze_ratio_y:.2f}"
        cv2.putText(frame, text1, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        text2 = f"minX = {min_x:.2f}, maxX = {max_x: .2f}, minY = {min_y:.2f}, maxY = {max_y: .2f}"
        cv2.putText(frame, text2, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    
        # Get the iris coordinates 
        left_x = int(smoothed_left_iris[0])
        left_y = int (smoothed_left_iris[1])
        right_x = int(smoothed_right_iris[0])
        right_y = int(smoothed_right_iris[1])

        # Display them on the screen
        cv2.putText(frame, f"Left iris: ({left_x}, {left_y})", (10, height - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 100, 255), 2)
        cv2.putText(frame, f"Right iris: ({right_x}, {right_y})", (10, height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 100, 255), 2)
        
        if smoothed_cursor is not None:
            norm_x = clamp(smoothed_cursor[0] / width, 0.0, 1.0)
            norm_y = clamp(smoothed_cursor[1] / height, 0.0, 1.0)
            gaze_producer.make_gaze_event(norm_x, norm_y, conf=face_conf)

    # There is a live video frame called frame, raw camera image 
    # I want my screen to look like a bathroom mirror, so MIRROR_VIEW = True, flip the frame sideways before showing it
    # How the code works in general: If MIRROR_VIEW is True, flip the image horizontally (left-right)
    # Otherwise, just use the image as-is
    if MIRROR_VIEW:
        # Flip the image horizontally (like a selfie)
        view = cv2.flip(frame, 1)
    else: 
        # Keep the image normal (not mirrored)
        view = frame
    cv2.imshow("MediaPipe Iris Tracking", view)
    # press 'f' to quit like he said in the YouTube video 

    key = cv2.waitKey(1) & 0xFF
    if key == ord('f'):
        break  # Exit the loop when 'f' is pressed
    # elif key == ord('c'):
        # recalibrate gaze range 
        # min_x, max_x = gaze_ratio_x, gaze_ratio_x
        #min_y, max_y = gaze_ratio_y, gaze_ratio_y
        
capture.release()
cv2.destroyAllWindows()
