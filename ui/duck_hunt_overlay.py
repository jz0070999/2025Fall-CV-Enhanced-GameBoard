import cv2
import mediapipe as mp
import time, random, math
import asyncio
import json
import threading
import websockets
from backbone.utils.capture_util import get_video_capture_api
from backbone.app.gaze_client import GazeClient
from backbone.app import iris_detection

TARGET_RADIUS_PX = 48
PINCH_THRESHOLD_PX = 40
HIT_COOLDOWN_S = 0.3
MOVE_ON_HIT = True
ROUND_TIME_S = 60
CAM_INDEX = 0
MIRROR_FEED = False
FONT = cv2.FONT_HERSHEY_SIMPLEX
WS_URL = "ws://127.0.0.1:8000/ws"


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
ui_message = None
ui_message_until = 0.0
ui_score = 0
backend_score = 0
backend_msg = ""


def start_ws_listener(on_message):
    async def listen():
        print(f"[UI] Attempting WebSocket connection to {WS_URL}...")
        try:
            async with websockets.connect(WS_URL) as ws:
                print("[UI] Connected to WebSocket. Listening for messages...")
                async for msg in ws:
                    try:
                        data = json.loads(msg)
                        source = data.get("source", "")
                        etype = data.get("type", "")
                        if source != "game_logic":
                            print(f"[UI] Ignored event from source={source}, type={etype}")
                            continue
                        if etype != "ui_update":
                            print(f"[UI] Ignored event type={etype}")
                            continue

                        on_message(data)
                    except json.JSONDecodeError:
                        print(f"[UI] Received malformed JSON: {msg}")
                    except Exception as e:
                        print(f"[UI] Error in message handler: {e}")
        except Exception as e:
            print(f"[UI] WebSocket listener error: {e}")
            print("[UI] Reconnecting in 3 seconds...")
            await asyncio.sleep(3)
            await listen()  # auto-reconnect if lost

    threading.Thread(target=lambda: asyncio.run(listen()), daemon=True).start()


def dist(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

def draw_ui_message(frame):
    global ui_message, ui_message_until, ui_score
    now = time.time()
    if ui_message and now < ui_message_until:
        h, w = frame.shape[:2]
        overlay = frame.copy()

        #semi-transparent black box
        box_h = 60
        cv2.rectangle(
            overlay, 
            (0, h - box_h - 10), 
            (w, h), 
            (0, 0, 0), 
            -1
        )
        alpha = 0.6
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

        # Centered message text
        text = ui_message
        size = cv2.getTextSize(text, FONT, 1.0, 2)[0]
        x = (w - size[0]) // 2
        y = h - 25
        cv2.putText(frame, text, (x, y), FONT, 1.0, (0, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(frame, f"Score: {ui_score}", (20, 45), FONT, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

    return frame


def random_target(w, h, r):
    return (
        random.randint(r + 30, w - r - 30),
        random.randint(r + 30, h - r - 30)
    )

def on_message(data):
    global backend_score, backend_msg
    msg = data.get("message", "")
    score = data.get("score", None)
    if score is not None:
        backend_score = score
    backend_msg = msg
    print(f"[UI] {msg} (Score: {score})")

def main():
    start_ws_listener(on_message)
    cap = cv2.VideoCapture(CAM_INDEX, apiPreference=get_video_capture_api())
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    ok, frame = cap.read()
    if not ok:
        print("No camera frames available.")
        return

    h, w = frame.shape[:2]
    target = random_target(w, h, TARGET_RADIUS_PX)
    score = 0
    last_shot_t = 0.0
    flash_until = 0.0
    start_t = time.time()
    end_t = start_t + ROUND_TIME_S if ROUND_TIME_S > 0 else float("inf")

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # Start background gaze client
    gaze_client = GazeClient()
    gaze_client.start()

    try:
        while (cv2.waitKey(1) & 0xFF) != 27:
            ok, frame = cap.read()
            if not ok:
                break

            if MIRROR_FEED:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            cross = None
            pinch_now = False
            pinch_dist_px = None

            if result.multi_hand_landmarks:
                hand = result.multi_hand_landmarks[0]
                lm = hand.landmark
                ix, iy = int(lm[8].x * w), int(lm[8].y * h)
                tx, ty = int(lm[4].x * w), int(lm[4].y * h)
                cross = (ix, iy)
                pinch_dist_px = dist((ix, iy), (tx, ty))
                if pinch_dist_px <= PINCH_THRESHOLD_PX:
                    pinch_now = True

                mp_drawing.draw_landmarks(
                    frame, hand, mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=1, circle_radius=1),
                    mp_drawing.DrawingSpec(color=(0, 200, 200), thickness=1)
                )

            # Send frame to gaze WS (throttled); send the displayed frame so coordinates align
            gaze_client.send_frame(frame)

            now = time.time()
            flash_active = now < flash_until

            if flash_active:
                cv2.circle(frame, target, TARGET_RADIUS_PX, (0, 255, 0), -1)
                cv2.circle(frame, target, TARGET_RADIUS_PX + 5, (255, 255, 255), 2)
            else:
                cv2.circle(frame, target, TARGET_RADIUS_PX, (0, 0, 255), 2)
                cv2.circle(frame, target, int(TARGET_RADIUS_PX * 0.6), (0, 0, 255), 2)
                cv2.circle(frame, target, int(TARGET_RADIUS_PX * 0.3), (0, 0, 255), 2)

            if cross:
                cx, cy = cross
                cv2.line(frame, (cx-12, cy), (cx+12, cy), (255, 255, 0), 2)
                cv2.line(frame, (cx, cy-12), (cx, cy+12), (255, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 6, (255, 255, 0), 2)
                if pinch_dist_px is not None:
                    cv2.putText(frame, f"pinch:{int(pinch_dist_px)}",
                                (cx+15, cy-10), FONT, 0.45, (255, 255, 0), 1, cv2.LINE_AA)

            # Draw gaze crosshair (eyes position)
            latest = gaze_client.get_latest()
            if latest and latest.get("detected", False):
                gx = max(0, min(w - 1, int(latest["x"] * w)))
                gy = max(0, min(h - 1, int(latest["y"] * h)))
                
                # Draw gaze rays if we have eye landmark data
                if "landmarks" in latest:
                    lm = latest["landmarks"]
                    # Debug: print to see if landmarks are present
                    print(f"Drawing landmarks: left_iris={lm.get('left_iris')}, right_iris={lm.get('right_iris')}")
                    
                    iris_detection.draw_gaze_rays_2d(
                        frame,
                        tuple(lm["left_eye_outer"]),
                        tuple(lm["left_eye_inner"]),
                        tuple(lm["right_eye_inner"]),
                        tuple(lm["right_eye_outer"]),
                        tuple(lm["left_iris"]),
                        tuple(lm["right_iris"]),
                    )
                    
                    # Draw yellow circles on the iris centers
                    cv2.circle(frame, tuple(lm["left_iris"]), 3, (0, 255, 255), -1)
                    cv2.circle(frame, tuple(lm["right_iris"]), 3, (0, 255, 255), -1)
                else:
                    print("No landmarks in latest data")
                
                iris_detection.draw_crosshair(frame, (gx, gy), 24, 10, (0, 0, 255), 2)
                
                # Display normalized gaze coordinates (like gaze_tracking_demo)
                cv2.putText(frame, f"nx={latest['x']:.2f} ny={latest['y']:.2f}",
                            (gx+14, gy-30), FONT, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
                cv2.putText(frame, f"face_conf={latest['confidence']:.2f}",
                            (gx+14, gy-12), FONT, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
            elif latest is not None and not latest.get("detected", False):
                # Show "Face not detected" message (like gaze_tracking_demo)
                cv2.putText(frame, "Face not detected",
                            (10, h - 50), FONT, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

            if cross and pinch_now and (now - last_shot_t) > HIT_COOLDOWN_S:
                last_shot_t = now
                if dist(cross, target) <= TARGET_RADIUS_PX:
                    score += 1
                    flash_until = now + 0.25
                    if MOVE_ON_HIT:
                        target = random_target(w, h, TARGET_RADIUS_PX)

            cv2.rectangle(frame, (10, 10), (230, 60), (0, 0, 0), -1)
            cv2.putText(frame, f"Score: {backend_score}", (20, 45),
                        FONT, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

            if ROUND_TIME_S > 0:
                remaining = max(0, int(end_t - now))
                cv2.putText(frame, f"Time: {remaining}s", (20, 65),
                            FONT, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
                if remaining == 0:
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (0, int(h*0.35)), (w, int(h*0.65)), (0, 0, 0), -1)
                    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
                    msg = f"Round Over! Final Score: {score}"
                    size = cv2.getTextSize(msg, FONT, 1.0, 2)[0]
                    cv2.putText(frame, msg, ((w - size[0]) // 2, h // 2),
                                FONT, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.imshow("Duck Hunt – Overlay", frame)
                    cv2.waitKey(2500)
                    break
            frame = draw_ui_message(frame)
            cv2.imshow("Duck Hunt – Overlay", frame)

    finally:
        hands.close()
        cap.release()
        gaze_client.stop()

if __name__ == "__main__":
    main()
