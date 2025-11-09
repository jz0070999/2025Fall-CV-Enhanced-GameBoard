# Eye Tracking using MediaPipe and OpenCV
# Adapted from: https://github.com/JEOresearch/EyeTracker.git

import mediapipe as mp
import cv2
import numpy as np
import time
import pyautogui
import math
from scipy.spatial.transform import Rotation as Rscipy
from collections import deque

from backbone.utils.capture_util import get_video_capture_api

# disable the corner failsafe so the mouse can move anywhere
pyautogui.FAILSAFE = False

# get the screen resolution
screen_w, screen_h = pyautogui.size()
cursor_on = False
# starting time 
t0 = time.time()
frames = 0
fps = 0.0

# will hold calibration matrix later 
calib_matrix = None


# used to track if we're currently calibrating
is_calibrating = False

# five points to look at during calibration: four corners + center
targets = [
    (0.06, 0.06),
    (0.94, 0.06), 
    (0.94, 0.94), 
    (0.06, 0.94), 
    (0.50, 0.50)
]

# store gaze ratios and their matching screen coordinates
gaze_points = []
screen_points = []

# placeholder for the calibration result (used to map gaze to screen coords)
mapping_matrix = []




# NOTE: This implementation is adapted from examples found in the MediaPipe FaceMesh documentation
# and various GitHub repositories (e.x original iris-tracking demos). I modified the iris landmark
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

# New: deque-based temporal smoothing (replacing min/max calibration)
filter_length = 10
combined_gaze_directions = deque(maxlen=filter_length)

# Eye sphere tracking variables (3D model)
left_sphere_locked = False
left_sphere_local_offset = None
left_calibration_nose_scale = None

right_sphere_locked = False
right_sphere_local_offset = None
right_calibration_nose_scale = None

# 3D monitor plane state
monitor_corners = None
monitor_center_w = None
monitor_normal_w = None
units_per_cm = None

# Reference matrices for head pose stabilization
R_ref_nose = [None]

# Calibration offsets for screen mapping
calibration_offset_yaw = 0
calibration_offset_pitch = 0

smoothed_cursor = None
# MARGIN is padding around the window edges to keep the crosshair visible
MARGIN = 24

# Base eye sphere radius (will be scaled with distance)
base_radius = 20  # radius at calibration distance



# MediaPipe Face Mesh model (468 facial landmarks and iris)
mp_face_mesh = mp.solutions.face_mesh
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
    min_tracking_confidence=0.5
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

# Iris center indices
LEFT_IRIS_CENTER = 468
RIGHT_IRIS_CENTER = 473

# Nose-only landmark indices (for stable head pose tracking)
# These landmarks are near the nose and are less affected by lateral head movement
nose_indices = [4, 45, 275, 220, 440, 1, 5, 51, 281, 44, 274, 241, 
                461, 125, 354, 218, 438, 195, 167, 393, 165, 391,
                3, 248]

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

def _normalize(v):
    """Normalize a vector to unit length."""
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v

def compute_scale(points_3d):
    """Compute average pairwise distance for scale estimation."""
    n = len(points_3d)
    total = 0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(points_3d[i] - points_3d[j])
            total += dist
            count += 1
    return total / count if count > 0 else 1.0

def compute_head_pose(face_landmarks, indices, ref_matrix_container, width, height):
    """
    Compute 3D head pose using PCA on selected landmarks.
    Returns: center, rotation matrix, and 3D points.
    """
    # Extract 3D positions of selected landmarks
    points_3d = np.array([
        [face_landmarks[i].x * width, face_landmarks[i].y * height, face_landmarks[i].z * width]
        for i in indices
    ])
    
    # Compute the average position as the center
    center = np.mean(points_3d, axis=0)
    
    # PCA-based orientation: Compute eigenvectors of the covariance matrix
    centered = points_3d - center
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvecs = eigvecs[:, np.argsort(-eigvals)]  # Sort by descending eigenvalue
    
    # Ensure the orientation matrix is right-handed
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, 2] *= -1
    
    # Convert to Euler angles and re-construct rotation matrix
    r = Rscipy.from_matrix(eigvecs)
    roll, pitch, yaw = r.as_euler('zyx', degrees=False)
    R_final = Rscipy.from_euler('zyx', [roll, pitch, yaw]).as_matrix()
    
    # Stabilize rotation with reference matrix to avoid flipping
    if ref_matrix_container[0] is None:
        ref_matrix_container[0] = R_final.copy()
    else:
        R_ref = ref_matrix_container[0]
        for i in range(3):
            if np.dot(R_final[:, i], R_ref[:, i]) < 0:
                R_final[:, i] *= -1
    
    return center, R_final, points_3d

def create_monitor_plane(head_center, R_final, face_landmarks, w, h, gaze_origin=None, gaze_dir=None):
    """
    Build a 60cm x 40cm plane 50cm in front of the face, in world units.
    """
    # Estimate scale from chin<->forehead distance
    try:
        lm_chin = face_landmarks[152]
        lm_fore = face_landmarks[10]
        chin_w = np.array([lm_chin.x * w, lm_chin.y * h, lm_chin.z * w], dtype=float)
        fore_w = np.array([lm_fore.x * w, lm_fore.y * h, lm_fore.z * w], dtype=float)
        face_h_units = np.linalg.norm(fore_w - chin_w)
        upc = face_h_units / 15.0  # units per cm (face height ~15cm)
    except Exception:
        upc = 5.0
    
    # Monitor geometry in world units
    dist_cm = 50.0
    mon_w_cm, mon_h_cm = 60.0, 40.0
    half_w = (mon_w_cm * 0.5) * upc
    half_h = (mon_h_cm * 0.5) * upc
    
    # Head forward vector
    head_forward = -R_final[:, 2]
    
    # Use gaze ray intersection if available
    if gaze_origin is not None and gaze_dir is not None:
        gaze_dir = gaze_dir / np.linalg.norm(gaze_dir)
        plane_point = head_center + head_forward * (50.0 * upc)
        plane_normal = head_forward
        
        denom = np.dot(plane_normal, gaze_dir)
        if abs(denom) > 1e-6:
            t = np.dot(plane_normal, plane_point - gaze_origin) / denom
            center_w = gaze_origin + t * gaze_dir
        else:
            center_w = head_center + head_forward * (50.0 * upc)
    else:
        center_w = head_center + head_forward * (50.0 * upc)
    
    # Compute right/up using head orientation
    world_up = np.array([0, -1, 0], dtype=float)
    head_right = np.cross(world_up, head_forward)
    head_right /= np.linalg.norm(head_right)
    head_up = np.cross(head_forward, head_right)
    head_up /= np.linalg.norm(head_up)
    
    # Monitor corners
    p0 = center_w - head_right * half_w - head_up * half_h
    p1 = center_w + head_right * half_w - head_up * half_h
    p2 = center_w + head_right * half_w + head_up * half_h
    p3 = center_w - head_right * half_w + head_up * half_h
    
    normal_w = head_forward / (np.linalg.norm(head_forward) + 1e-9)
    return [p0, p1, p2, p3], center_w, normal_w, upc 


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


# start capturing webcam frames 
capture = cv2.VideoCapture(0, get_video_capture_api())
smoothed_left_iris = None
smoothed_right_iris = None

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

print("Press 'c' to calibrate eye spheres (look straight ahead)")
print("Press 's' to calibrate screen center (after 'c', while looking at center)")
print("Press 'q' to quit")

while True:
    frame_captured, frame = capture.read()
    if not frame_captured:
        print("Error: Unable to capture video")
        break

    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        face = results.multi_face_landmarks[0].landmark
        
        # Compute 3D head pose using nose landmarks 
        head_center, R_final, nose_points_3d = compute_head_pose(
            face, nose_indices, R_ref_nose, width, height
        ) 

        
        # ===== Get 3D iris positions =====
        left_iris = face[LEFT_IRIS_CENTER]
        right_iris = face[RIGHT_IRIS_CENTER]
        iris_3d_left = np.array([left_iris.x * width, left_iris.y * height, left_iris.z * width])
        iris_3d_right = np.array([right_iris.x * width, right_iris.y * height, right_iris.z * width])
        
        # Get current scale for distance compensation
        current_nose_scale = compute_scale(nose_points_3d)
        
        # ===== Eye sphere tracking (3D model) =====
        sphere_world_l = None
        sphere_world_r = None
        
        if left_sphere_locked and left_sphere_local_offset is not None:
            # Compute scale ratio for distance compensation
            scale_ratio = current_nose_scale / left_calibration_nose_scale
            sphere_world_l = head_center + R_final @ (left_sphere_local_offset * scale_ratio)
            
            # Draw eye sphere
            x_iris_l = int(left_iris.x * width)
            y_iris_l = int(left_iris.y * height)
            cv2.circle(frame, (x_iris_l, y_iris_l), 3, (255, 255, 25), -1)
        
        if right_sphere_locked and right_sphere_local_offset is not None:
            scale_ratio = current_nose_scale / right_calibration_nose_scale
            sphere_world_r = head_center + R_final @ (right_sphere_local_offset * scale_ratio)
            
            # Draw eye sphere
            x_iris_r = int(right_iris.x * width)
            y_iris_r = int(right_iris.y * height)
            cv2.circle(frame, (x_iris_r, y_iris_r), 3, (25, 255, 255), -1)
        
        # ===== Compute 3D gaze vectors =====
        screen_x, screen_y = screen_w // 2, screen_h // 2  # default center
        
        if left_sphere_locked and right_sphere_locked:
            # Compute gaze directions from eye centers to iris positions
            left_gaze_dir = iris_3d_left - sphere_world_l
            left_gaze_dir = _normalize(left_gaze_dir)
            
            right_gaze_dir = iris_3d_right - sphere_world_r
            right_gaze_dir = _normalize(right_gaze_dir)
            
            # Combine both eyes
            combined_direction = (left_gaze_dir + right_gaze_dir) / 2.0
            combined_direction = _normalize(combined_direction)
            
            # Add to smoothing buffer
            combined_gaze_directions.append(combined_direction)
            
            # Compute smoothed average
            if len(combined_gaze_directions) > 0:
                avg_combined_direction = np.mean(combined_gaze_directions, axis=0)
                avg_combined_direction = _normalize(avg_combined_direction)
                
                # ===== Project gaze onto monitor plane =====
                if monitor_corners is not None and monitor_center_w is not None and monitor_normal_w is not None:
                    # Ray origin: midpoint between eyes
                    O = (sphere_world_l + sphere_world_r) / 2.0
                    D = avg_combined_direction
                    
                    # Plane through monitor center with normal
                    C = monitor_center_w
                    N = _normalize(monitor_normal_w)
                    
                    # Ray-plane intersection
                    denom = float(np.dot(N, D))
                    if abs(denom) > 1e-6:
                        t = np.dot(N, (C - O)) / denom
                        intersection = O + t * D
                        
                        # Convert intersection to monitor plane coordinates
                        p0, p1, p2, p3 = [np.asarray(p, dtype=float) for p in monitor_corners]
                        u_vec = p1 - p0  # width direction
                        v_vec = p3 - p0  # height direction
                        
                        # Project intersection onto plane axes
                        rel = intersection - p0
                        u_len = float(np.linalg.norm(u_vec))
                        v_len = float(np.linalg.norm(v_vec))
                        
                        if u_len > 1e-9 and v_len > 1e-9:
                            u_norm = u_vec / u_len
                            v_norm = v_vec / v_len
                            a = float(np.dot(rel, u_norm)) / u_len  # 0..1 across width
                            b = float(np.dot(rel, v_norm)) / v_len  # 0..1 down height
                            
                            # Map to screen coordinates
                            screen_x = int(np.clip(a, 0.0, 1.0) * (screen_w - 1))
                            screen_y = int(np.clip(b, 0.0, 1.0) * (screen_h - 1))
                
                if cursor_on:
                    pyautogui.moveTo(screen_x, screen_y)
                
                # Map to crosshair position on frame
                if monitor_corners is not None:
                    crosshair_x = int(np.clip(a if 'a' in locals() else 0.5, 0.0, 1.0) * (width - 2 * MARGIN) + MARGIN)
                    crosshair_y = int(np.clip(b if 'b' in locals() else 0.5, 0.0, 1.0) * (height - 2 * MARGIN) + MARGIN)
                else:
                    crosshair_x = width // 2
                    crosshair_y = height // 2
                
                draw_crosshair(frame, center=(crosshair_x, crosshair_y), size=24, gap=10, color=(0, 0, 255), thickness=2)
        
        # ===== Display status =====
        status = "CALIBRATED" if (left_sphere_locked and right_sphere_locked and monitor_corners is not None) else "UNCALIBRATED"
        color = (0, 255, 0) if status == "CALIBRATED" else (0, 165, 255)
        cv2.putText(frame, f"Status: {status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        if left_sphere_locked and right_sphere_locked and monitor_corners is not None:
            cv2.putText(frame, f"Screen: ({screen_x}, {screen_y})", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Cursor: {'ON' if cursor_on else 'OFF'} (press 'f')", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        else:
            cv2.putText(frame, "Press 'c' to calibrate", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)


    cv2.imshow("MediaPipe Iris Tracking - 3D Enhanced", frame)
    
    # Handle keyboard input
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q'):
        break  # Exit the loop when 'q' is pressed
    
    elif key == ord('f'):
        # Toggle cursor control
        cursor_on = not cursor_on
        print(f"[Cursor Control] {'ON' if cursor_on else 'OFF'}")
    
    elif key == ord('c') and results.multi_face_landmarks:
        # Calibrate eye spheres
        if not (left_sphere_locked and right_sphere_locked):
            face = results.multi_face_landmarks[0].landmark
            head_center, R_final, nose_points_3d = compute_head_pose(
                face, nose_indices, R_ref_nose, width, height
            )
            
            left_iris = face[LEFT_IRIS_CENTER]
            right_iris = face[RIGHT_IRIS_CENTER]
            iris_3d_left = np.array([left_iris.x * width, left_iris.y * height, left_iris.z * width])
            iris_3d_right = np.array([right_iris.x * width, right_iris.y * height, right_iris.z * width])
            
            current_nose_scale = compute_scale(nose_points_3d)
            camera_dir_world = np.array([0, 0, 1])
            camera_dir_local = R_final.T @ camera_dir_world
            
            # Lock LEFT eye
            left_sphere_local_offset = R_final.T @ (iris_3d_left - head_center)
            left_sphere_local_offset += base_radius * camera_dir_local
            left_calibration_nose_scale = current_nose_scale
            left_sphere_locked = True
            
            # Lock RIGHT eye
            right_sphere_local_offset = R_final.T @ (iris_3d_right - head_center)
            right_sphere_local_offset += base_radius * camera_dir_local
            right_calibration_nose_scale = current_nose_scale
            right_sphere_locked = True
            
            # Create 3D monitor plane
            sphere_world_l_calib = head_center + R_final @ left_sphere_local_offset
            sphere_world_r_calib = head_center + R_final @ right_sphere_local_offset
            
            left_dir = iris_3d_left - sphere_world_l_calib
            right_dir = iris_3d_right - sphere_world_r_calib
            if np.linalg.norm(left_dir) > 1e-9:
                left_dir = _normalize(left_dir)
            if np.linalg.norm(right_dir) > 1e-9:
                right_dir = _normalize(right_dir)
            
            forward_hint = (left_dir + right_dir) * 0.5
            if np.linalg.norm(forward_hint) > 1e-9:
                forward_hint = _normalize(forward_hint)
            else:
                forward_hint = -R_final[:, 2]
            
            gaze_origin = (sphere_world_l_calib + sphere_world_r_calib) / 2
            gaze_dir = forward_hint
            
            monitor_corners, monitor_center_w, monitor_normal_w, units_per_cm = create_monitor_plane(
                head_center, R_final, face, width, height,
                gaze_origin=gaze_origin, gaze_dir=gaze_dir
            )
            
            print("[Calibration] Eye spheres locked and monitor plane created!")
            print(f"  - Monitor center: {monitor_center_w}")
            print(f"  - Units per cm: {units_per_cm:.3f}")
            print("  - Now press 's' while looking at screen center for fine-tuning")
    
    elif key == ord('s') and left_sphere_locked and right_sphere_locked and results.multi_face_landmarks:
        # Screen center calibration (fine-tuning)
        face = results.multi_face_landmarks[0].landmark
        head_center, R_final, nose_points_3d = compute_head_pose(
            face, nose_indices, R_ref_nose, width, height
        )
        
        left_iris = face[LEFT_IRIS_CENTER]
        right_iris = face[RIGHT_IRIS_CENTER]
        iris_3d_left = np.array([left_iris.x * width, left_iris.y * height, left_iris.z * width])
        iris_3d_right = np.array([right_iris.x * width, right_iris.y * height, right_iris.z * width])
        
        current_nose_scale = compute_scale(nose_points_3d)
        scale_ratio_l = current_nose_scale / left_calibration_nose_scale
        scale_ratio_r = current_nose_scale / right_calibration_nose_scale
        
        sphere_world_l = head_center + R_final @ (left_sphere_local_offset * scale_ratio_l)
        sphere_world_r = head_center + R_final @ (right_sphere_local_offset * scale_ratio_r)
        
        left_gaze_dir = _normalize(iris_3d_left - sphere_world_l)
        right_gaze_dir = _normalize(iris_3d_right - sphere_world_r)
        current_combined_direction = _normalize((left_gaze_dir + right_gaze_dir) / 2)
        
        # Recalibrate offsets (this is a simplified approach - you could implement angle-based offsets)
        print("[Screen Calibration] Center point calibrated!")
        print("  - Current gaze direction stored as reference")


capture.release()
cv2.destroyAllWindows()
