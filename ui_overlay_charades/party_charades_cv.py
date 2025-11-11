"""
Party Charades – OCR + Pose-based Gestures

Flow per round:
 1. Player draws a card and holds it in the CENTER of the camera.
 2. OCR reads the card word and sends an 'ocr.recognized' event to Backbone.
 3. UI starts a 15s timer and checks your pose with MediaPipe Pose.
 4. When your pose matches the card's gesture enough frames in a row,
    you get a point and a 'gesture.result' event is sent.

Gestures (static poses – hold them for a moment):
 - DEER / MOOSE: both hands up near or above your head like antlers.
 - WIZARD: raise one arm clearly up like casting a spell.
 - PIRATE: hold one hand across your chest like a hook.
 - SHARK: hands together in front of your chest like a shark mouth.
 - KNIGHT: arm horizontal above your head (like a sword held sideways).
"""

import time
import uuid
from dataclasses import dataclass
from collections import deque, Counter, defaultdict
from datetime import datetime, timezone

import cv2
import numpy as np
import pytesseract
import requests
import mediapipe as mp

# ---------- Settings / logging ----------

API_BASE = "http://127.0.0.1:8000"  # Backbone server
session = requests.Session()

# Path to Tesseract executable (adjust if needed)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Tesseract config tuned for a single word
TESSERACT_CONFIG = r"--oem 1 --psm 7 -l eng"

# Card vocabulary – the words written on the cards
# NOTE: ROBOT has been removed
CARD_VOCAB = {"WIZARD", "DEER", "MOOSE", "PIRATE", "SHARK", "KNIGHT"}

# Show only high-level events in the terminal
DEBUG = False

# Button rects (x1, y1, x2, y2) updated every frame by the overlay
HOME_START_BTN_RECT = None
FINISH_BTN_RECT = None


def debug(msg: str) -> None:
    if DEBUG:
        print(msg)


# ---------- Simple UI helpers (for buttons / centered text) ----------

def draw_center_text(img, text, y, scale=1.0, color=(255, 255, 255), thickness=2):
    h, w, _ = img.shape
    size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = (w - size[0]) // 2
    cv2.putText(
        img,
        text,
        (x, int(y)),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_button(img, x1, y1, x2, y2, label, filled=False, color=(255, 255, 255)):
    if filled:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        text_color = (0, 0, 0)
    else:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        text_color = color

    w = x2 - x1
    h = y2 - y1
    scale = 0.8
    thickness = 2
    tsize, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    tx = x1 + (w - tsize[0]) // 2
    ty = y1 + (h + tsize[1]) // 2

    cv2.putText(
        img,
        label,
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def point_in_rect(x, y, rect):
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


# Helpful text that appears on screen during ACTING
CARD_INSTRUCTIONS = {
    "DEER": "DEER: Hold both hands up by your head like antlers.",
    "MOOSE": "MOOSE: Hold both hands up by your head like antlers.",
    "WIZARD": "WIZARD: Raise one arm clearly up like casting a spell.",
    # UPDATED: describe motion for PIRATE
    "PIRATE": "PIRATE: Swing your forearm up and down like a pirate hook in front of your chest.",
    "SHARK": "SHARK: Put both hands together like a shark mouth in front of your chest.",
    # UPDATED: describe sword-swing motion for KNIGHT
    "KNIGHT": "KNIGHT: Swing your arm side to side like a sword.",
}


# ---------- Backend event helpers ----------

def _iso_utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def post_event(payload: dict) -> bool:
    """Send JSON event to POST /event on the Backbone backend."""
    try:
        resp = session.post(f"{API_BASE}/event", json=payload, timeout=0.5)
        resp.raise_for_status()
        return True
    except requests.RequestException as e:
        # keep this visible
        print(f"[UI WARN] Failed to POST /event: {e}")
        return False


def send_ocr_recognized_event(recognized_text: str, tess_conf_0_100: float) -> None:
    """
    Match orchestrator schema:

    {
      "schemaVersion": "v1.0",
      "eventId": "...",
      "eventType": "ocr.recognized",
      "module": "ocr",
      "timestamp": "...",
      "data": {
        "recognizedText": "DEER",
        "confidence": 0.96
      }
    }
    """
    recognized_text = (recognized_text or "").strip().upper()
    payload = {
        "schemaVersion": "v1.0",
        "eventId": str(uuid.uuid4()),
        "eventType": "ocr.recognized",
        "module": "ocr",
        "timestamp": _iso_utc_now(),
        "data": {
            "recognizedText": recognized_text,
            "confidence": round(float(tess_conf_0_100) / 100.0, 2),
        },
    }
    debug(f"[UI] OCR EVENT: {payload}")
    post_event(payload)


def send_gesture_result_event(card: str | None, success: bool, elapsed: float, max_seconds: int = 15) -> None:
    """Send result of gesture round (schema already seen in your logs)."""
    payload = {
        "schemaVersion": "v1.0",
        "eventId": str(uuid.uuid4()),
        "eventType": "gesture.result",
        "module": "ui_overlay_charades",
        "timestamp": _iso_utc_now(),
        "data": {
            "card": (card or "").strip().upper() if card else None,
            "success": bool(success),
            "elapsedSeconds": float(round(elapsed, 2)),
            "maxSeconds": int(max_seconds),
        },
    }
    print(f"[UI] Round result: card={payload['data']['card']}, success={success}, elapsed={elapsed:.2f}s")
    post_event(payload)


# ---------- OCR helpers ----------

def _norm(s: str) -> str:
    return (s or "").strip().upper()


def map_card_for_game(recognized: str) -> str:
    # Let MOOSE behave as DEER internally
    if recognized == "MOOSE":
        return "DEER"
    return recognized


def extract_card_roi(frame):
    """Crop central region where card is expected."""
    h, w, _ = frame.shape
    x1 = int(w * 0.25)
    x2 = int(w * 0.75)
    y1 = int(h * 0.25)
    y2 = int(h * 0.75)
    roi = frame[y1:y2, x1:x2]
    return roi, x1, y1


def preprocess_for_ocr(frame):
    """Preprocess frame for Tesseract to read handwriting better."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    th_adapt = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        31,
        10,
    )
    _, th_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.bitwise_and(th_adapt, th_otsu)

    kernel = np.ones((2, 2), np.uint8)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)
    return th


def run_ocr(ocr_image, x_offset=0, y_offset=0):
    """Return list of (text, conf, (x,y,w,h)) filtered to CARD_VOCAB."""
    if len(ocr_image.shape) == 2:
        ocr_for_tess = cv2.cvtColor(ocr_image, cv2.COLOR_GRAY2RGB)
    else:
        ocr_for_tess = cv2.cvtColor(ocr_image, cv2.COLOR_BGR2RGB)

    data = pytesseract.image_to_data(
        ocr_for_tess,
        output_type=pytesseract.Output.DICT,
        config=TESSERACT_CONFIG,
    )

    results = []
    for i, text in enumerate(data["text"]):
        text = text.strip()
        if not text:
            continue
        try:
            conf = float(data["conf"][i])
        except Exception:
            conf = -1.0

        if conf < 10:
            continue

        x, y, w, h = (
            data["left"][i] + x_offset,
            data["top"][i] + y_offset,
            data["width"][i],
            data["height"][i],
        )

        norm_text = _norm(text)
        if norm_text not in CARD_VOCAB:
            continue

        results.append((norm_text, conf, (x, y, w, h)))

    return results


def stable_card_from_history(history, min_support=1, min_confidence=25.0):
    """
    Quickly pick a stable card:
      - appears in >= min_support frames
      - avg conf >= min_confidence
    """
    if not history:
        return None, None, None, 0

    counts = Counter()
    confs = defaultdict(list)
    last_bbox = {}

    for frame_res in history:
        seen = set()
        for t, c, b in frame_res:
            if t in seen:
                continue
            seen.add(t)
            counts[t] += 1
            confs[t].append(c)
            last_bbox[t] = b

    best_card = None
    best_conf = None
    best_bbox = None
    best_count = 0

    for t, n in counts.items():
        if n >= min_support:
            avg_conf = float(np.mean(confs[t])) if confs[t] else 0.0
            if avg_conf < min_confidence:
                continue
            if best_card is None or avg_conf > best_conf:
                best_card = t
                best_conf = avg_conf
                best_bbox = last_bbox.get(t, (0, 0, 0, 0))
                best_count = n

    if best_card is None:
        return None, None, None, 0

    x, y, w, h = best_bbox
    bbox_dict = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
    return best_card, best_conf, bbox_dict, best_count


# ---------- Pose-based gesture logic ----------

mp_pose = mp.solutions.pose


def _get(lms, idx, w, h):
    lm = lms.landmark[idx]
    return lm.x * w, lm.y * h, lm.visibility


def is_deer_pose(lms, w, h):
    """DEER/MOOSE: both hands up near or above head like antlers."""
    nose_x, nose_y, nose_vis = _get(lms, mp_pose.PoseLandmark.NOSE, w, h)
    lw_x, lw_y, lw_vis = _get(lms, mp_pose.PoseLandmark.LEFT_WRIST, w, h)
    rw_x, rw_y, rw_vis = _get(lms, mp_pose.PoseLandmark.RIGHT_WRIST, w, h)

    if min(nose_vis, lw_vis, rw_vis) < 0.5:
        return False

    # both wrists around head height or slightly above
    if not (lw_y < nose_y + 0.08 * h and rw_y < nose_y + 0.08 * h):
        return False

    # some horizontal spread so they aren't touching
    if abs(lw_x - rw_x) < 0.05 * w:
        return False

    return True


def is_wizard_pose(lms, w, h):
    """WIZARD: one arm clearly raised up like casting a spell (either arm)."""
    nose_x, nose_y, nose_vis = _get(lms, mp_pose.PoseLandmark.NOSE, w, h)
    ls_x, ls_y, ls_vis = _get(lms, mp_pose.PoseLandmark.LEFT_SHOULDER, w, h)
    rs_x, rs_y, rs_vis = _get(lms, mp_pose.PoseLandmark.RIGHT_SHOULDER, w, h)
    lw_x, lw_y, lw_vis = _get(lms, mp_pose.PoseLandmark.LEFT_WRIST, w, h)
    rw_x, rw_y, rw_vis = _get(lms, mp_pose.PoseLandmark.RIGHT_WRIST, w, h)

    if min(nose_vis, ls_vis, rs_vis, lw_vis, rw_vis) < 0.5:
        return False

    # If either wrist is clearly above the nose -> count as spell cast
    if lw_y < nose_y - 0.05 * h:
        return True
    if rw_y < nose_y - 0.05 * h:
        return True

    # Or clearly above its shoulder by a margin
    if lw_y < ls_y - 0.08 * h:
        return True
    if rw_y < rs_y - 0.08 * h:
        return True

    return False


# --- NEW: small motion histories for PIRATE and KNIGHT ---
pirate_history = deque(maxlen=8)
knight_history = deque(maxlen=8)


def is_pirate_pose(lms, w, h):
    """
    PIRATE: one hand across chest doing an up–down "arghh" hook motion.
    We look for a wrist near the chest that moves vertically over recent frames.
    """
    ls_x, ls_y, ls_vis = _get(lms, mp_pose.PoseLandmark.LEFT_SHOULDER, w, h)
    rs_x, rs_y, rs_vis = _get(lms, mp_pose.PoseLandmark.RIGHT_SHOULDER, w, h)
    lh_x, lh_y, lh_vis = _get(lms, mp_pose.PoseLandmark.LEFT_HIP, w, h)
    rh_x, rh_y, rh_vis = _get(lms, mp_pose.PoseLandmark.RIGHT_HIP, w, h)
    lw_x, lw_y, lw_vis = _get(lms, mp_pose.PoseLandmark.LEFT_WRIST, w, h)
    rw_x, rw_y, rw_vis = _get(lms, mp_pose.PoseLandmark.RIGHT_WRIST, w, h)

    if min(ls_vis, rs_vis, lh_vis, rh_vis, lw_vis, rw_vis) < 0.5:
        return False

    torso_center_x = (ls_x + rs_x) / 2.0
    torso_top_y = min(ls_y, rs_y)
    torso_bottom_y = max(lh_y, rh_y)

    def wrist_in_chest_band(wx, wy):
        # In vertical band between shoulders and hips (chest / stomach)
        if not (torso_top_y + 0.07 * h < wy < torso_bottom_y - 0.07 * h):
            return False
        # Horizontally near middle of torso (across chest)
        if abs(wx - torso_center_x) > 0.18 * w:
            return False
        return True

    # record history of wrists
    pirate_history.append((time.time(), lw_x, lw_y, rw_x, rw_y))

    # If we don't have enough history yet, allow the old static chest pose as a fallback.
    if len(pirate_history) < 4:
        if wrist_in_chest_band(lw_x, lw_y) or wrist_in_chest_band(rw_x, rw_y):
            return True
        return False

    # Check vertical swing for each wrist within chest band over recent frames
    times = [t for (t, _, _, _, _) in pirate_history]

    def vertical_swing(index_is_left: bool) -> bool:
        ys = []
        for (_, l_x, l_y, r_x, r_y) in pirate_history:
            if index_is_left:
                if wrist_in_chest_band(l_x, l_y):
                    ys.append(l_y)
            else:
                if wrist_in_chest_band(r_x, r_y):
                    ys.append(r_y)
        if len(ys) < 3:
            return False
        y_min = min(ys)
        y_max = max(ys)
        # need a decent up/down range
        if (y_max - y_min) > 0.10 * h:
            return True
        return False

    if vertical_swing(True) or vertical_swing(False):
        return True

    return False


def is_shark_pose(lms, w, h):
    """SHARK: hands together in front of chest."""
    ls_x, ls_y, ls_vis = _get(lms, mp_pose.PoseLandmark.LEFT_SHOULDER, w, h)
    rs_x, rs_y, rs_vis = _get(lms, mp_pose.PoseLandmark.RIGHT_SHOULDER, w, h)
    lw_x, lw_y, lw_vis = _get(lms, mp_pose.PoseLandmark.LEFT_WRIST, w, h)
    rw_x, rw_y, rw_vis = _get(lms, mp_pose.PoseLandmark.RIGHT_WRIST, w, h)

    if min(ls_vis, rs_vis, lw_vis, rw_vis) < 0.5:
        return False

    # Wrists very close horizontally
    if abs(lw_x - rw_x) > 0.12 * w:
        return False

    # Around chest height (between shoulders, slightly below)
    chest_y = (ls_y + rs_y) / 2.0
    if not (chest_y - 0.12 * h < lw_y < chest_y + 0.20 * h):
        return False
    if not (chest_y - 0.12 * h < rw_y < chest_y + 0.20 * h):
        return False

    return True


def is_knight_pose(lms, w, h):
    """
    KNIGHT: swing your arm like a sword.
    We look for a clear side-to-side horizontal swing of a wrist
    in the upper-body area over recent frames.
    """
    nose_x, nose_y, nose_vis = _get(lms, mp_pose.PoseLandmark.NOSE, w, h)
    lw_x, lw_y, lw_vis = _get(lms, mp_pose.PoseLandmark.LEFT_WRIST, w, h)
    rw_x, rw_y, rw_vis = _get(lms, mp_pose.PoseLandmark.RIGHT_WRIST, w, h)
    ls_x, ls_y, ls_vis = _get(lms, mp_pose.PoseLandmark.LEFT_SHOULDER, w, h)
    rs_x, rs_y, rs_vis = _get(lms, mp_pose.PoseLandmark.RIGHT_SHOULDER, w, h)

    if min(nose_vis, lw_vis, rw_vis, ls_vis, rs_vis) < 0.5:
        return False

    # record history of wrists
    knight_history.append((time.time(), lw_x, lw_y, rw_x, rw_y))

    if len(knight_history) < 4:
        return False

    t0, lw_x0, lw_y0, rw_x0, rw_y0 = knight_history[0]
    t1, lw_x1, lw_y1, rw_x1, rw_y1 = knight_history[-1]
    dt = t1 - t0
    if dt <= 0:
        return False

    chest_y = (ls_y + rs_y) / 2.0

    def horizontal_swing(x0, y0, x1, y1):
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        y_mid = (y0 + y1) / 2.0

        # need a big horizontal move, but not a lot of vertical change
        if dx < 0.18 * w:
            return False
        if dy > 0.25 * h:
            return False
        # keep swing in upper body (around head / chest)
        if not (nose_y - 0.30 * h < y_mid < chest_y + 0.20 * h):
            return False
        return True

    if horizontal_swing(lw_x0, lw_y0, lw_x1, lw_y1):
        return True
    if horizontal_swing(rw_x0, rw_y0, rw_x1, rw_y1):
        return True

    return False


def check_gesture_for_card(card: str, pose_landmarks, frame_shape) -> bool:
    """Dispatch to card-specific pose rules."""
    if pose_landmarks is None:
        return False

    h, w, _ = frame_shape
    card = (card or "").upper()
    if card == "MOOSE":
        card = "DEER"

    if card == "DEER":
        return is_deer_pose(pose_landmarks, w, h)
    if card == "WIZARD":
        return is_wizard_pose(pose_landmarks, w, h)
    if card == "PIRATE":
        return is_pirate_pose(pose_landmarks, w, h)
    if card == "SHARK":
        return is_shark_pose(pose_landmarks, w, h)
    if card == "KNIGHT":
        return is_knight_pose(pose_landmarks, w, h)

    return False


# ---------- Game state & UI overlay ----------

@dataclass
class GameState:
    # NEW: start on a home screen
    state: str = "HOME"  # HOME, SHOW_CARD, ACTING, ROUND_COMPLETE
    state_since: float = time.time()
    round_start: float = 0.0
    last_round_success: bool | None = None
    score: int = 0
    current_card_raw: str | None = None
    current_card_game: str | None = None
    current_card_conf: float = 0.0
    gesture_hits: int = 0


def draw_overlay(frame, game_state: GameState, time_limit: int, card_bbox):
    global HOME_START_BTN_RECT, FINISH_BTN_RECT

    # reset button rects each frame
    HOME_START_BTN_RECT = None
    FINISH_BTN_RECT = None

    h, w, _ = frame.shape

    # Title
    cv2.putText(
        frame,
        "Party Charades",
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Score (only meaningful after game starts)
    cv2.putText(
        frame,
        f"Score: {game_state.score}",
        (w - 180, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    lines = []
    color = (200, 200, 200)

    # -------- HOME screen --------
    if game_state.state == "HOME":
        draw_center_text(frame, "Welcome To the Card and Gesture Game", h * 0.30, scale=0.9)
        draw_center_text(frame, "Click START to begin", h * 0.38, scale=0.8)

        # Start button centered
        btn_w, btn_h = 220, 60
        x1 = int((w - btn_w) / 2)
        y1 = int(h * 0.50)
        x2 = x1 + btn_w
        y2 = y1 + btn_h
        HOME_START_BTN_RECT = (x1, y1, x2, y2)
        draw_button(frame, x1, y1, x2, y2, "START", filled=True, color=(0, 255, 0))

        draw_center_text(frame, "Press 'q' to quit anytime.", h * 0.90, scale=0.6)

    else:
        # Show Finish button in game states (top-right)
        btn_w, btn_h = 140, 45
        x2 = w - 20
        x1 = x2 - btn_w
        y1 = 50
        y2 = y1 + btn_h
        FINISH_BTN_RECT = (x1, y1, x2, y2)
        draw_button(frame, x1, y1, x2, y2, "FINISH", filled=False, color=(0, 0, 255))

        # Only show card box while in SHOW_CARD (no boxes in gesture mode)
        if game_state.state == "SHOW_CARD" and card_bbox is not None:
            x, y, w_b, h_b = card_bbox
            cv2.rectangle(frame, (x, y), (x + w_b, y + h_b), (0, 255, 0), 2)

        if game_state.state == "SHOW_CARD":
            lines = [
                "Draw a card and hold it in the CENTER of the camera.",
                "Use BIG, DARK, ALL-CAPS letters.",
                "Waiting for OCR to read the card...",
            ]

        elif game_state.state == "ACTING":
            now = time.time()
            elapsed = now - game_state.round_start
            remaining = max(0, time_limit - elapsed)

            card_label = game_state.current_card_game or game_state.current_card_raw or "???"
            lines = [
                f"Act out: {card_label}",
                f"Time remaining: {int(remaining)} seconds",
                f"Pose hits: {game_state.gesture_hits} / 4",
            ]

            # Add movement instructions
            instr_key = (game_state.current_card_game or game_state.current_card_raw or "").upper()
            instr = CARD_INSTRUCTIONS.get(instr_key)
            if instr:
                lines.append(instr)

            color = (0, 255, 0)

            # Timer bar
            bar_x = 10
            bar_y = h - 40
            bar_w = w - 20
            bar_h = 20
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (100, 100, 100), 2)
            if time_limit > 0:
                filled_w = int(bar_w * (remaining / time_limit))
                cv2.rectangle(
                    frame,
                    (bar_x, bar_y),
                    (bar_x + filled_w, bar_y + bar_h),
                    (0, 255, 0),
                    -1,
                )

        elif game_state.state == "ROUND_COMPLETE":
            card_label = game_state.current_card_game or game_state.current_card_raw or "the card"
            if game_state.last_round_success:
                lines = [
                    f"Nice! You acted out: {card_label}",
                    "You earned 1 point.",
                    "Draw another card and show it.",
                ]
                color = (0, 200, 255)
            else:
                lines = [
                    f"Time's up for: {card_label}",
                    "No point this round.",
                    "Draw another card and show it.",
                ]
                color = (0, 128, 255)

        else:
            lines = [f"Unknown state: {game_state.state}"]
            color = (0, 0, 255)

    # Draw text lines (for all states except HOME where we used center text)
    if game_state.state != "HOME":
        y = 75
        for line in lines:
            cv2.putText(
                frame,
                line,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )
            y += 30

        cv2.putText(
            frame,
            "Press 'q' to quit.",
            (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

    return frame


# ---------- Main loop ----------

def main():
    global HOME_START_BTN_RECT, FINISH_BTN_RECT

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("[UI ERROR] Could not open camera.")
        return

    WIN_NAME = "Party Charades (Pose Gestures)"
    cv2.namedWindow(WIN_NAME)

    pose_detector = mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    game_state = GameState(state="HOME", state_since=time.time())

    TIME_LIMIT = 15
    # Slightly more precision: wait a bit longer before counting, and need 4 hits
    MIN_ACTING_BEFORE_SUCCESS = 0.8  # seconds before we start counting hits
    REQUIRED_GESTURE_HITS = 4        # was 3 – now a bit stricter

    ocr_history = deque(maxlen=3)
    last_frame_ocr_bbox = None

    should_quit = False

    print("[UI] Party Charades started.")
    print("     Click START to begin. Then draw a card and hold it in the CENTER.")

    # Mouse callback for START / FINISH buttons
    def on_mouse(event, x, y, flags, param):
        nonlocal game_state, should_quit
        global HOME_START_BTN_RECT, FINISH_BTN_RECT

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if game_state.state == "HOME" and HOME_START_BTN_RECT is not None:
            if point_in_rect(x, y, HOME_START_BTN_RECT):
                game_state.state = "SHOW_CARD"
                game_state.state_since = time.time()
                print("[UI] Game started – hold a card in the center of the camera.")

        elif game_state.state in ("SHOW_CARD", "ACTING", "ROUND_COMPLETE") and FINISH_BTN_RECT is not None:
            if point_in_rect(x, y, FINISH_BTN_RECT):
                print("[UI] Finish button clicked. Exiting game.")
                should_quit = True

    cv2.setMouseCallback(WIN_NAME, on_mouse)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.time()

        # NOTE: imshow & waitKey happen AFTER overlay so buttons are visible

        pose_landmarks = None

        # ---------- SHOW_CARD: OCR phase ----------
        if game_state.state == "SHOW_CARD":
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or should_quit:
                break

            card_roi, off_x, off_y = extract_card_roi(frame)
            ocr_img = preprocess_for_ocr(card_roi)
            results = run_ocr(ocr_img, x_offset=off_x, y_offset=off_y)
            ocr_history.append(results)

            if results:
                _, _, (x, y, w_b, h_b) = results[0]
                last_frame_ocr_bbox = (x, y, w_b, h_b)
            else:
                last_frame_ocr_bbox = None

            card_raw, avg_conf, bbox, count = stable_card_from_history(
                ocr_history,
                min_support=1,
                min_confidence=25.0,
            )

            if card_raw is not None:
                card_game = map_card_for_game(card_raw)

                game_state.current_card_raw = card_raw
                game_state.current_card_game = card_game
                game_state.current_card_conf = avg_conf
                game_state.state = "ACTING"
                game_state.round_start = now
                game_state.state_since = now
                game_state.last_round_success = None
                game_state.gesture_hits = 0

                send_ocr_recognized_event(card_raw, avg_conf)
                print(
                    f"[UI] New round: {card_raw} (as {card_game}), "
                    f"confidence={avg_conf:.1f}. Act it out!"
                )

        # ---------- ACTING: pose-based gesture ----------
        elif game_state.state == "ACTING":
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or should_quit:
                break

            elapsed = now - game_state.round_start
            remaining = TIME_LIMIT - elapsed

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose_detector.process(rgb)
            pose_landmarks = result.pose_landmarks

            if remaining > 0:
                if elapsed >= MIN_ACTING_BEFORE_SUCCESS and pose_landmarks:
                    if check_gesture_for_card(
                        game_state.current_card_game or game_state.current_card_raw,
                        pose_landmarks,
                        frame.shape,
                    ):
                        game_state.gesture_hits += 1
                    else:
                        # decay slowly, don't reset to zero immediately
                        game_state.gesture_hits = max(0, game_state.gesture_hits - 1)

                if game_state.gesture_hits >= REQUIRED_GESTURE_HITS:
                    game_state.score += 1
                    game_state.last_round_success = True
                    game_state.state = "ROUND_COMPLETE"
                    game_state.state_since = now
                    total_elapsed = elapsed
                    send_gesture_result_event(
                        game_state.current_card_game or game_state.current_card_raw,
                        success=True,
                        elapsed=total_elapsed,
                        max_seconds=TIME_LIMIT,
                    )

            else:
                game_state.last_round_success = False
                game_state.state = "ROUND_COMPLETE"
                game_state.state_since = now
                send_gesture_result_event(
                    game_state.current_card_game or game_state.current_card_raw,
                    success=False,
                    elapsed=TIME_LIMIT,
                    max_seconds=TIME_LIMIT,
                )

        # ---------- ROUND_COMPLETE ----------
        elif game_state.state == "ROUND_COMPLETE":
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or should_quit:
                break

            if now - game_state.state_since > 2.0:
                game_state.state = "SHOW_CARD"
                game_state.state_since = now
                game_state.current_card_raw = None
                game_state.current_card_game = None
                game_state.current_card_conf = 0.0
                game_state.gesture_hits = 0
                ocr_history.clear()
                last_frame_ocr_bbox = None
                print("[UI] Ready for next card – hold it in the center of the camera.")

        else:
            # HOME or any other non-game state just respond to q / finish
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or should_quit:
                break

        frame = draw_overlay(
            frame,
            game_state,
            TIME_LIMIT,
            last_frame_ocr_bbox,
        )

        cv2.imshow(WIN_NAME, frame)

    pose_detector.close()
    cap.release()
    cv2.destroyAllWindows()
    print("[UI] Party Charades stopped.")


if __name__ == "__main__":
    main()
