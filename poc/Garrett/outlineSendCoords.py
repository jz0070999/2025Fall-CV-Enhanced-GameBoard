import cv2
import numpy as np
import os

NFEATURES = 1000
MATCH_RATIO = 0.65
MIN_MATCH_COUNT = 15

# Load feature cache once at import time
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_FILE = os.path.join(SCRIPT_DIR, "card_features.npz")

if not os.path.exists(CACHE_FILE):
    raise FileNotFoundError(f"Missing cached feature file: {CACHE_FILE}")

data = np.load(CACHE_FILE, allow_pickle=True)
all_features = dict(data.items())

# Build reference card database
ref_cards = []
for name, fdata in all_features.items():
    fdata = fdata.item()
    keypoints = [
        cv2.KeyPoint(
            pt[0][0], pt[0][1], pt[1], pt[2], pt[3], int(pt[4]), int(pt[5])
        )
        for pt in fdata["keypoints"]
    ]
    h, w = fdata["shape"]
    corners = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
    ref_cards.append({
        "name": name,
        "kp": keypoints,
        "des": fdata["descriptors"],
        "corners": corners
    })

orb = cv2.ORB_create(nfeatures=NFEATURES)
bf = cv2.BFMatcher(cv2.NORM_HAMMING)


def detect_card_from_frame(frame):
    """Returns [(x1,y1),(x2,y2),(x3,y3),(x4,y4)] or None."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kp_frame, des_frame = orb.detectAndCompute(gray, None)
    if des_frame is None:
        return None

    for ref in ref_cards:
        matches = bf.knnMatch(ref["des"], des_frame, k=2)
        good = []

        for pair in matches:
            if len(pair) != 2:
                continue  # skip invalid match (only 1 neighbor)
            m, n = pair
            if m.distance < MATCH_RATIO * n.distance:
                good.append(m)

        if len(good) >= MIN_MATCH_COUNT:
            src_pts = np.float32([ref["kp"][m.queryIdx].pt for m in good]).reshape(-1,1,2)
            dst_pts = np.float32([kp_frame[m.trainIdx].pt for m in good]).reshape(-1,1,2)

            H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            if H is not None:
                proj = cv2.perspectiveTransform(ref["corners"], H)
                coords = [(int(p[0][0]), int(p[0][1])) for p in proj]
                return coords

    return None
