import cv2 as cv
import numpy as np
import random, time

# --- tweakables ---
AREA_THRESH = 12000      # how big the color blob must be to count
HOLD_FRAMES = 8          # frames you must hold the color to score
TARGET_COOLDOWN = 0.8    # seconds between scores
S_MIN, V_MIN = 120, 80   # saturation/value floors to reject dull stuff
# -------------------

# Windows beep (optional)
try:
    import winsound
    def ding():
        winsound.Beep(880, 120); winsound.Beep(988, 120)
except Exception:
    def ding(): pass

# HSV ranges
R1 = (np.array([0,   S_MIN, V_MIN]), np.array([10, 255, 255]))   # red low band
R2 = (np.array([170, S_MIN, V_MIN]), np.array([180,255, 255]))   # red high band
G  = (np.array([35,  S_MIN, V_MIN]), np.array([85, 255, 255]))   # green
B  = (np.array([95,  S_MIN, V_MIN]), np.array([130,255, 255]))   # blue

COLOR_RANGES = {
    "RED":  [R1, R2],
    "GREEN":[G],
    "BLUE": [B],
}

kernel = np.ones((5,5), np.uint8)

def area_and_bbox(hsv, ranges):
    mask_total = None
    for lo, hi in ranges:
        m = cv.inRange(hsv, lo, hi)
        mask_total = m if mask_total is None else cv.bitwise_or(mask_total, m)
    mask_total = cv.morphologyEx(mask_total, cv.MORPH_OPEN, kernel)
    mask_total = cv.morphologyEx(mask_total, cv.MORPH_CLOSE, kernel)
    cnts, _ = cv.findContours(mask_total, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0, mask_total, None
    c = max(cnts, key=cv.contourArea)
    area = int(cv.contourArea(c))
    x, y, w, h = cv.boundingRect(c)
    return area, mask_total, (x, y, w, h)

cap = cv.VideoCapture(0, cv.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit("Camera not available. Close other apps or check privacy settings.")

score = 0
target = random.choice(list(COLOR_RANGES.keys()))
seen_frames = 0
last_score = 0.0
show_mask = True

try:
    while True:
        ok, frame = cap.read()
        if not ok: break
        frame = cv.flip(frame, 1)
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

        # compute detection for each color (for HUD) and for target (for scoring)
        areas = {}
        masks = {}
        bboxes = {}
        for name, ranges in COLOR_RANGES.items():
            a, m, bb = area_and_bbox(hsv, ranges)
            areas[name], masks[name], bboxes[name] = a, m, bb

        # draw target bbox if big enough
        t_area = areas[target]
        if t_area >= AREA_THRESH and bboxes[target] is not None:
            x, y, w, h = bboxes[target]
            cv.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            seen_frames += 1
        else:
            seen_frames = 0

        # score if held long enough and cooldown passed
        now = time.time()
        if seen_frames >= HOLD_FRAMES and now - last_score > TARGET_COOLDOWN:
            score += 1
            last_score = now
            seen_frames = 0
            ding()
            target = random.choice(list(COLOR_RANGES.keys()))

        # HUD
        cv.putText(frame, f"Find: {target}", (10, 32), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,200,255), 2)
        cv.putText(frame, f"Score: {score}", (10, 64), cv.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
        cv.putText(frame, f"Areas  R:{areas['RED']}  G:{areas['GREEN']}  B:{areas['BLUE']}", (10, 96),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2)
        cv.putText(frame, "Keys: N=new target  R=reset  +/- area  ,/. hold  M=mask  Q/Esc=quit",
                   (10, frame.shape[0]-12), cv.FONT_HERSHEY_SIMPLEX, 0.55, (220,220,220), 1)

        cv.imshow("Color Game", frame)
        if show_mask:
            cv.imshow("mask", masks[target])

        k = cv.waitKey(1) & 0xFF
        if k in (27, ord('q')): break
        if k in (ord('n'), ord('N')):
            target = random.choice(list(COLOR_RANGES.keys())); seen_frames = 0
        if k in (ord('r'), ord('R')):
            score = 0; seen_frames = 0
        if k in (ord('+'), ord('=')):  # raise threshold
            AREA_THRESH = min(AREA_THRESH + 2000, 200000)
        if k in (ord('-'), ord('_')):  # lower threshold
            AREA_THRESH = max(1000, AREA_THRESH - 2000)
        if k == ord(','):  # less hold frames
            HOLD_FRAMES = max(1, HOLD_FRAMES - 1)
        if k == ord('.'):  # more hold frames
            HOLD_FRAMES += 1
        if k in (ord('m'), ord('M')):
            show_mask = not show_mask
finally:
    cap.release()
    cv.destroyAllWindows()
