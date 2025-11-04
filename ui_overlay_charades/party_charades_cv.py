# party_charades_cv.py — Start Screen + Simple Charades (Moose/Pirate/Strongman/Airplane)
# Requires: pip install opencv-contrib-python mediapipe numpy

import cv2, time, random, math, numpy as np
import mediapipe as mp

# ---------- Config ----------
TARGETS = {
    "moose":      "Make antlers with your hands near your head",
    "pirate":     "Right hand bent like a hook near your face",
    "strongman":  "Flex both arms; fists near shoulders",
    "airplane":   "Stretch both arms straight out horizontally",
}
ROUND_TIME = 20  # seconds

WINDOW_NAME = "Party Charades"

# ---------- Setup ----------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(model_complexity=1)
mp_draw = mp.solutions.drawing_utils
LM = mp_pose.PoseLandmark
font = cv2.FONT_HERSHEY_SIMPLEX

# App state
mode = "START"        # "START" | "GAME"
score = 0
current_target = None
round_start = 0.0
round_active = False

# ---------- Helpers ----------
def get_xy(lms, idx, w, h):
    lm = lms[idx]
    return int(lm.x * w), int(lm.y * h)

def angle(a, b, c):
    ax, ay = a; bx, by = b; cx, cy = c
    ab = (ax-bx, ay-by)
    cb = (cx-bx, cy-by)
    dot = ab[0]*cb[0] + ab[1]*cb[1]
    lab = math.hypot(*ab); lcb = math.hypot(*cb)
    if lab*lcb == 0: return 180
    v = max(-1, min(1, dot/(lab*lcb)))
    return math.degrees(math.acos(v))

# ---------- Pose definitions ----------
def is_moose(lms, w, h):
    nose = get_xy(lms, LM.NOSE, w, h)
    lw = get_xy(lms, LM.LEFT_WRIST, w, h)
    rw = get_xy(lms, LM.RIGHT_WRIST, w, h)
    ls = get_xy(lms, LM.LEFT_SHOULDER, w, h)
    rs = get_xy(lms, LM.RIGHT_SHOULDER, w, h)
    head_y = min(nose[1], ls[1], rs[1])
    return lw[1] < head_y and rw[1] < head_y

def is_pirate(lms, w, h):
    rw = get_xy(lms, LM.RIGHT_WRIST, w, h)
    rs = get_xy(lms, LM.RIGHT_SHOULDER, w, h)
    re = get_xy(lms, LM.RIGHT_ELBOW, w, h)
    near = math.hypot(rw[0]-rs[0], rw[1]-rs[1]) < 0.3*w
    bent = angle(rw, re, rs) < 90
    return near and bent

def is_strongman(lms, w, h):
    lw, le, ls = get_xy(lms, LM.LEFT_WRIST, w, h), get_xy(lms, LM.LEFT_ELBOW, w, h), get_xy(lms, LM.LEFT_SHOULDER, w, h)
    rw, re, rs = get_xy(lms, LM.RIGHT_WRIST, w, h), get_xy(lms, LM.RIGHT_ELBOW, w, h), get_xy(lms, LM.RIGHT_SHOULDER, w, h)
    aL = angle(lw, le, ls)
    aR = angle(rw, re, rs)
    elbows_bent = (30 <= aL <= 110) and (30 <= aR <= 110)
    wrists_near_shoulders = (abs(lw[1]-ls[1]) < 0.12*h) and (abs(rw[1]-rs[1]) < 0.12*h)
    fists_close_to_shoulders = (abs(lw[0]-ls[0]) < 0.18*w) and (abs(rw[0]-rs[0]) < 0.18*w)
    return elbows_bent and wrists_near_shoulders and fists_close_to_shoulders

def is_airplane(lms, w, h):
    lw = get_xy(lms, LM.LEFT_WRIST, w, h)
    rw = get_xy(lms, LM.RIGHT_WRIST, w, h)
    ls = get_xy(lms, LM.LEFT_SHOULDER, w, h)
    rs = get_xy(lms, LM.RIGHT_SHOULDER, w, h)
    level_L = abs(lw[1]-ls[1]) < 0.10*h
    level_R = abs(rw[1]-rs[1]) < 0.10*h
    wide = abs(lw[0]-rw[0]) > 0.75*w
    return level_L and level_R and wide

CLASSIFIERS = {
    "moose": is_moose,
    "pirate": is_pirate,
    "strongman": is_strongman,
    "airplane": is_airplane,
}

# ---------- Game control ----------
def new_round():
    global current_target, round_start, round_active
    current_target = random.choice(list(TARGETS.keys()))
    round_start = time.time()
    round_active = True

# ---------- Start screen renderer ----------
def draw_start_screen(frame):
    h, w = frame.shape[:2]
    title = "Party Charades — Computer Vision"
    rules = [
        "How to play:",
        "• You'll get a random pose prompt (Moose, Pirate, Strongman, Airplane).",
        "• Copy the pose before the timer hits zero.",
        "• If recognized, you score +1 and a new prompt appears.",
        "",
        "Controls:",
        "• ENTER = Start | Q = Quit | ESC (in game) = Back to Start",
    ]
    # background wash
    overlay = frame.copy()
    cv2.rectangle(overlay, (0,0), (w,h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    # title
    cv2.putText(frame, title, (40, 80), font, 1.0, (0,255,255), 2)
    y = 140
    for line in rules:
        cv2.putText(frame, line, (40, y), font, 0.7, (255,255,255), 2)
        y += 38
    cv2.putText(frame, "Press ENTER to begin", (40, h-40), font, 0.9, (60,200,60), 2)

# ---------- Main loop ----------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("❌ No camera found.")

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    if mode == "START":
        draw_start_screen(frame)
        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10):  # ENTER
            score = 0
            new_round()
            mode = "GAME"
        elif key == ord('q'):
            break
        continue

    # -------- GAME mode --------
    # Pose detection
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)
    lms = result.pose_landmarks.landmark if result.pose_landmarks else None

    time_left = max(0, ROUND_TIME - (time.time() - round_start))

    # Recognition
    if lms and round_active:
        if CLASSIFIERS[current_target](lms, w, h):
            score += 1
            round_active = False

    # Draw HUD
    cv2.putText(frame, f"Charade: {current_target.upper()}", (20, 40), font, 1, (0,255,255), 2)
    cv2.putText(frame, TARGETS[current_target], (20, 75), font, 0.6, (255,255,255), 2)
    cv2.putText(frame, f"Time Left: {int(time_left)}s", (20, h-60), font, 0.8, (255,255,0), 2)
    cv2.putText(frame, f"Score: {score}", (20, h-25), font, 0.8, (0,255,0), 2)

    if result.pose_landmarks:
        mp_draw.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    # End-of-round handling
    if not round_active or time_left <= 0:
        msg = "✅ Great Job!" if not round_active else "⏰ Time's Up!"
        cv2.putText(frame, msg, (w//2-130, h//2), font, 1, (0,255,0) if not round_active else (0,0,255), 3)
        cv2.imshow(WINDOW_NAME, frame)
        cv2.waitKey(1000)
        new_round()
        continue

    cv2.imshow(WINDOW_NAME, frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == 27:  # ESC to go back to start
        mode = "START"

cap.release()
cv2.destroyAllWindows()
