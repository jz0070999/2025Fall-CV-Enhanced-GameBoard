import cv2
import numpy as np
import os
from collections import deque
import requests
import threading

script_dir = os.path.dirname(os.path.abspath(__file__))

# --- Card border templates ---
cards_to_track = [
    {
        "name": "border_pokemon",
        "template": cv2.imread(os.path.join(script_dir, "pokemonCardback.jpg")),
        "color": (0, 0, 255),  # red
        "smooth_buffer": deque(maxlen=10)  # how many frames are saved, higher # more smoothed, less # more quick computing
    },
    
    {
        "name": "border_magic",
        "template": cv2.imread(os.path.join(script_dir, "magicCardback.jpg")),
        "color": (0, 255, 0),  # green
        "smooth_buffer": deque(maxlen=5)
    }
]

orb = cv2.ORB_create(nfeatures=1750)
bf = cv2.BFMatcher(cv2.NORM_HAMMING)

for card in cards_to_track:
    gray_temp = cv2.cvtColor(card["template"], cv2.COLOR_BGR2GRAY)
    kp, des = orb.detectAndCompute(gray_temp, None)
    card["kp"] = kp
    card["des"] = des
    h, w = card["template"].shape[:2]
    card["corners"] = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)

MIN_MATCH_COUNT = 20

def send_event(card_name, corners):
    def _send():
        event = {
            "card_name": card_name,
            "corners": [{"x": int(x), "y": int(y)} for (x, y) in corners]
        }

        try:
            resp = requests.post("http://127.0.0.1:8000/event", json=event)
            print(f"[EVENT] sent {card_name}: {corners} {resp.status_code}")
        except Exception as e:
            print(f"[ERROR] failed to send event: {e}")
    threading.Thread(target=_send, daemon=True).start()

# --- Video capture ---
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kp_frame, des_frame = orb.detectAndCompute(gray, None)
    if des_frame is None:
        cv2.imshow("Border Tracking", frame)
        if cv2.waitKey(1) == 27:
            break
        continue

    for card in cards_to_track:
        matches = bf.knnMatch(card["des"], des_frame, k=2)
        good = []
        for m_n in matches:
            if len(m_n) == 2:
                m, n = m_n
                if m.distance < 0.7 * n.distance:
                    good.append(m)

        if len(good) >= MIN_MATCH_COUNT:
            src_pts = np.float32([card["kp"][m.queryIdx].pt for m in good]).reshape(-1,1,2)
            dst_pts = np.float32([kp_frame[m.trainIdx].pt for m in good]).reshape(-1,1,2)

            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            if H is not None:
                projected = cv2.perspectiveTransform(card["corners"], H)

                card["smooth_buffer"].append(projected)
                avg_corners = np.mean(card["smooth_buffer"], axis=0)
                mask_border = np.zeros_like(frame, dtype=np.uint8)
                cv2.fillPoly(mask_border, [np.int32(avg_corners)], card["color"])
                alpha = 0.6
                frame = cv2.addWeighted(frame, 1 - alpha, mask_border, alpha, 0)
                cv2.polylines(frame, [np.int32(avg_corners)], True, (255, 255, 255), 2)

                corner_coords = []

                for i, pt in enumerate(avg_corners):
                    x, y = int(pt[0][0]), int(pt[0][1])
                    corner_coords.append((x, y))
                    cv2.circle(frame, (x, y), 5, (255, 255, 255), -1)
                    cv2.putText(frame, f"({x},{y})", (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                cv2.putText(frame, card["name"], tuple(np.int32(avg_corners[0][0])), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

                send_event(card["name"], corner_coords)

    cv2.imshow("Border Tracking", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
