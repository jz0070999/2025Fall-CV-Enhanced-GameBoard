import cv2
import numpy as np
import os
import glob
import time
import msvcrt

def detect_cards(cam, card_dir, show_preview=True):
    NFEATURES = 1000
    MATCH_RATIO = 0.55
    MIN_MATCH_COUNT = 15
    FRAME_SCALE = 1.0
    COORD_INTERVAL = 0.5

    orb = cv2.ORB_create(nfeatures=NFEATURES)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    ref_cards = []
    for path in glob.glob(os.path.join(card_dir, "*.png")):
        name = os.path.splitext(os.path.basename(path))[0]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        kp, des = orb.detectAndCompute(img, None)
        if des is None: continue
        h, w = img.shape
        corners = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
        ref_cards.append({"name": name, "kp": kp, "des": des, "corners": corners})

    if not ref_cards:
        raise RuntimeError("No valid reference cards found in card_dir.")

    if isinstance(cam, int):
        cap = cv2.VideoCapture(cam)
    else:
        cap = cam

    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    last_send_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Downscale
        small = cv2.resize(frame, None, fx=FRAME_SCALE, fy=FRAME_SCALE)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        kp_frame, des_frame = orb.detectAndCompute(gray, None)
        if des_frame is None:
            if show_preview:
                cv2.imshow("Webcam Preview", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            continue

        detections = []
        for ref in ref_cards:
            matches = bf.knnMatch(ref["des"], des_frame, k=2)
            good = []
            for m_n in matches:
                if len(m_n) != 2: continue
                m, n = m_n
                if m.distance < MATCH_RATIO * n.distance:
                    good.append(m)
                if len(good) > 50: break

            if len(good) >= MIN_MATCH_COUNT:
                src_pts = np.float32([ref["kp"][m.queryIdx].pt for m in good]).reshape(-1,1,2)
                dst_pts = np.float32([kp_frame[m.trainIdx].pt for m in good]).reshape(-1,1,2)
                H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                if H is not None:
                    proj = cv2.perspectiveTransform(ref["corners"], H)
                    proj /= FRAME_SCALE
                    coords = [(int(p[0][0]), int(p[0][1])) for p in proj]
                    detections.append({"name": ref["name"], "coords": coords})

        now = time.time()
        if detections and (now - last_send_time >= COORD_INTERVAL):
            last_send_time = now
            yield detections

        if show_preview:
            cv2.imshow("Webcam Preview", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
        else:
            if msvcrt.kbhit():
                key = msvcrt.getch()
                if key == b'\x1b':
                    break

    cap.release()
    if show_preview:
        cv2.destroyAllWindows()
