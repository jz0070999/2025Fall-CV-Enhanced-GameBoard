import cv2
import numpy as np
import os
import time

def detect_card(cam, show_preview=False):
    NFEATURES = 1000
    MATCH_RATIO = 0.65
    MIN_MATCH_COUNT = 15
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    CACHE_FILE = os.path.join(SCRIPT_DIR, "card_features.npz")

    # Load cached features
    if not os.path.exists(CACHE_FILE):
        raise FileNotFoundError(f"Missing cached feature file: {CACHE_FILE}")

    data = np.load(CACHE_FILE, allow_pickle=True)
    all_features = dict(data.items())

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
        ref_cards.append({"name": name, "kp": keypoints, "des": fdata["descriptors"], "corners": corners})

    orb = cv2.ORB_create(nfeatures=NFEATURES)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    cap = cv2.VideoCapture(cam) if isinstance(cam, int) else cam
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    # Process frames until a match is found
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp_frame, des_frame = orb.detectAndCompute(gray, None)
        if des_frame is None:
            if show_preview:
                cv2.imshow("Preview", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            continue

        for ref in ref_cards:
            matches = bf.knnMatch(ref["des"], des_frame, k=2)
            good = [m for m, n in matches if len([m, n]) == 2 and m.distance < MATCH_RATIO * n.distance]
            if len(good) >= MIN_MATCH_COUNT:
                src_pts = np.float32([ref["kp"][m.queryIdx].pt for m in good]).reshape(-1,1,2)
                dst_pts = np.float32([kp_frame[m.trainIdx].pt for m in good]).reshape(-1,1,2)
                H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                if H is not None:
                    proj = cv2.perspectiveTransform(ref["corners"], H)
                    coords = [(int(p[0][0]), int(p[0][1])) for p in proj]
                    #cap.release()
                    if show_preview:
                        cv2.destroyAllWindows()
                    return [{"name": ref["name"], "coords": coords}]

        if show_preview:
            cv2.imshow("Preview", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    #cap.release()
    #if show_preview:
    #   cv2.destroyAllWindows()
    
    time.sleep(0.5)
    return None
