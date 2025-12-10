"""
Live OCR demo with smoothing:
 - captures webcam feed
 - preprocesses frames
 - runs Tesseract OCR
 - uses a rolling history (last 5 OCR results) 
 -  shows text that appears consistently (min 3 out of 5 frames)
 - main thread: fast camera capture + drawing
 - OCR worker thread: preprocesses + runs Tesseract + maintains stability history
 - Event worker thread: posts stable OCR events to backbone
 - uses fuzzy vocab matching and light upscaling for better accuracy
"""

import cv2
import pytesseract
import numpy as np
from collections import deque, Counter, defaultdict
import json
import time
import requests
import uuid
from datetime import datetime, timezone
from queue import Queue
import threading
import difflib
import os
from outlineSendCoords import detect_card_from_frame

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR/tesseract.exe"  # path to tesseract executable

def load_config():
    here = os.path.dirname(__file__)
    candidates = [
        os.path.join(here, "config.json"),
        os.path.join(here, "..", "config.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, "r") as f:
                return json.load(f)
    raise FileNotFoundError("config.json not found near OCR script")

_config = load_config()
SERVER_IP = _config.get("server_ip", "127.0.0.1")
SERVER_PORT = _config.get("server_port", 8000)
API_BASE = f"http://{SERVER_IP}:{SERVER_PORT}"

# Tesseract config 
TESSERACT_CONFIG = r'--oem 1 --psm 6'
# logging
def log(msg: str):
    """Lightweight logger with thread name + timestamp for demo visibility."""
    print(f"[{time.strftime('%H:%M:%S')}] [{threading.current_thread().name}] {msg}")

# history of OCR results
history = deque(maxlen=5)
history_lock = threading.Lock()

# predefined vocabulary (placeholder)
CARD_VOCAB = {"WIZARD", "SHARK", "KNIGHT", "PIRATE", "DRAGON", "DEER"}

# normalize text for matching
def _norm(s: str) -> str:
    return (s or "").strip().upper()

def _fuzzy_vocab_match(token: str):
    if not token:
        return None

    token = token.upper()

    # Exact match
    if token in CARD_VOCAB:
        return token

    # difflib
    matches = difflib.get_close_matches(token, CARD_VOCAB, n=1, cutoff=0.6)
    if not matches:
        return None

    match = matches[0]

    if abs(len(match) - len(token)) > 2:
        return None

    ratio = difflib.SequenceMatcher(None, token, match).ratio()
    if ratio < 0.75:
        return None

    return match.upper()

# cleans up each frame for better OCR
def preprocess_for_ocr(frame):
    """
    High-quality preprocessing pipeline for Tesseract.
    Designed for card titles: sharp, high-contrast, clean edges.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    gray = cv2.normalize(gray, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    th = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5
    )

    # 5. Morphological OPEN (remove noise without merging letters)
    kernel = np.ones((2, 2), np.uint8)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)

    return th


def run_ocr(ocr_image):
    """
    Run Tesseract OCR on the preprocessed image.
    Returns: list of (text, confidence, bbox).
    """
    SCALE = 1.6  # strong upscale (helps Tesseract)

    # Convert grayscale → RGB for Tesseract
    if len(ocr_image.shape) == 2:
        base = cv2.cvtColor(ocr_image, cv2.COLOR_GRAY2RGB)
    else:
        base = cv2.cvtColor(ocr_image, cv2.COLOR_BGR2RGB)

    # Upscale for clarity
    ocr_for_tess = cv2.resize(
        base, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR
    )

    # Run Tesseract
    data = pytesseract.image_to_data(
        ocr_for_tess,
        output_type=pytesseract.Output.DICT,
        config=TESSERACT_CONFIG
    )

    results = []
    inv = 1.0 / SCALE  # scale back boxes

    for i, raw_text in enumerate(data["text"]):
        text = (raw_text or "").strip()
        if not text:
            continue

        # Confidence
        try:
            conf = float(data["conf"][i])
        except:
            conf = -1

        if conf < 20:  
            continue

        # Bounding box on scaled image
        sx = int(data["left"][i])
        sy = int(data["top"][i])
        sw = int(data["width"][i])
        sh = int(data["height"][i])

        # Map back to original
        x = int(sx * inv)
        y = int(sy * inv)
        w = max(1, int(sw * inv))
        h = max(1, int(sh * inv))

        # Normalize for vocab checking
        token = _norm(text)
        vocab = _fuzzy_vocab_match(token)
        if not vocab:
            continue

        results.append((vocab, conf, (x, y, w, h)))

    # print("OCR: ", results)
    return results


def draw_smooth(frame, history, min_support = 1):
    """
    draw boxes for text that appears in >= 3 frames
    """
    if not history:
        return frame

    # counts frequency of each recognized word across history
    all_results = [text for frame_res in history for (text, conf, box) in frame_res]
    counts = Counter(all_results) # ++

    # boxes for the latest frame results, if stable
    for frame_res in history[-1]: 
        text, conf, (x, y, w, h) = frame_res
        if counts[text] >= min_support:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label = f"{text} ({int(conf)})" # show confidence too
            # label above box, not offscreen
            cv2.putText( 
                frame,
                label,
                (x, max(y - 8, 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )
            # returns display image
    return frame

# JSON events
def stable_events(history, frame_idx, min_support=3):
    if not history: # needed
        return []
    #counter and confidence lists
    counts = Counter()
    confs = defaultdict(list)
    last_bbox = {}
    # iterate through history
    for frame_res in history:
        seen = set() # avoid double counting in same frame
        for t, c, b in frame_res:
            if t in seen:
                continue
            seen.add(t)
            counts[t] += 1
            confs[t].append(c)
            last_bbox[t] = b
    events = [] # list of events
    for t, n in counts.items(): # checking if stable
        if n >= min_support:
            x, y, w, h = last_bbox.get(t, (0, 0, 0, 0))
            avg_conf = float(np.mean(confs[t])) if confs[t] else 0.0
            events.append({ # structure of event (internal)
                "eventType": "card",
                "value": t,
                "confidence": round(avg_conf, 2),
                "bbox": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
                "countInWindow": int(n)
            })
    return events

session = requests.Session()         # reusing TCP connection (faster)

def post_event(event: dict) -> bool:
    """
    Send a single OCR event to POST /event.
    Returns True if the server responded OK, else False (non-fatal).
    """
    try:
        payload = dict(event)
        # Preserve the event's ISO8601 timestamp; add a separate epoch for ordering if needed
        resp = session.post(f"{API_BASE}/event", json=payload, timeout=0.5)
        resp.raise_for_status()       # errors
        return True
    except requests.RequestException as e:
        # crash log
        print(f"[WARN] POST /event failed: {e}")
        return False

def _iso_utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def build_ocr_event(recognized_text: str, tess_conf_0_100: float) -> dict:
    # required schema
    return {
        "schemaVersion": "v1.0",
        "eventId": str(uuid.uuid4()),
        "eventType": "ocr.recognized",
        "timestamp": _iso_utc_now(),
        "module": "ocr",
        "data": {
            "recognizedText": (recognized_text or "").strip().upper(),
            "confidence": round(float(tess_conf_0_100) / 100.0, 2)  # convert 0..100 -> 0..1
        }
    }

# worker threads 

def ocr_worker(frame_queue: Queue, event_queue: Queue,emitted_tokens: set,process_every_n: int, stop_flag: threading.Event):
    """
    Background worker:
      - pulls frames from queue
      - runs preprocess + OCR on sampled frames
      - updates shared history
      - enqueues stable OCR events for posting
    """
    print("[OCR] worker started")
    while not stop_flag.is_set():
        item = frame_queue.get()
        if item is None:
            break  # sentinel for shutdown

        frame_idx, frame = item

        # Safety: Only handle sampled frames (main already enforces this).
        if frame_idx % process_every_n != 0:
            continue

        ocr_img = preprocess_for_ocr(frame)
        results = run_ocr(ocr_img)

        # update stability history + compute events atomically
        with history_lock:
            history.append(results)
            events = stable_events(history, frame_idx, min_support=3)

        # dedupe and queue events
        for evt in events:
            token = evt["value"]
            if token not in emitted_tokens:
                emitted_tokens.add(token)
                event = build_ocr_event(evt["value"], evt["confidence"])
                print(json.dumps(event))
                event_queue.put(event)

    print("[OCR] worker stopped")

def event_worker(event_queue: Queue, stop_flag: threading.Event):
    """
    Background worker:
      - pulls events from queue
      - posts them to the backbone
    """
    print("[EVENT] worker started")
    while not stop_flag.is_set():
        event = event_queue.get()
        if event is None:
            break  # sentinel
        post_event(event)
    print("[EVENT] worker stopped")

def rect_from_quad(quad):
    """
    Convert detected quadrilateral corner coordinates into a clean
    bounding rectangle defined by only two points:

        top-left  (x1, y1)
        bottom-right (x2, y2)

    quad format:
        [(x1,y1), (x2,y2), (x3,y3), (x4,y4)]

    This simplifies cropping.
    """
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    return (min(xs), min(ys), max(xs), max(ys))

def main():
    cap = cv2.VideoCapture(0)  # webcam
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # set width
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)  # set height
    # needed
    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        return

    frame_count = 0  # count frames
    PROCESS_EVERY_N = 8  # OCR every N frames
    emitted_tokens = set()

    # queues and synchronization
    frame_queue = Queue(maxsize=4)   # buffer
    event_queue = Queue(maxsize=32)
    stop_flag = threading.Event()

    # workers
    ocr_thread = threading.Thread(
        target=ocr_worker,
        args=(frame_queue, event_queue, emitted_tokens, PROCESS_EVERY_N, stop_flag),
        daemon=True
    )
    poster_thread = threading.Thread(
        target=event_worker,
        args=(event_queue, stop_flag),
        daemon=True
    )
    ocr_thread.start()
    poster_thread.start()

    try:
        card_coords = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # detect the card from the frame (returns 4 corner points)
            new_coords = detect_card_from_frame(frame)

            if new_coords is not None:
                card_coords = new_coords

            crop_frame = frame

            if card_coords:
                # Convert 4 points -> bounding rectangle
                x1, y1, x2, y2 = rect_from_quad(card_coords)

                # clamp to image bounds
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1], x2)
                y2 = min(frame.shape[0], y2)

                # Valid crop check
                if x2 > x1 and y2 > y1:
                    crop_frame = frame[y1:y2, x1:x2]
                else:
                    crop_frame = frame

            if frame_count % PROCESS_EVERY_N == 0:
                if not frame_queue.full():
                    frame_queue.put((frame_count, crop_frame.copy()))

            display_frame = frame.copy()
            if card_coords:
                # Draw rectangular bounding box instead of polygon
                x1, y1, x2, y2 = rect_from_quad(card_coords)
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

            with history_lock:
                if history:
                    display_frame = draw_smooth(display_frame, history)
            cv2.imshow("Live OCR (demo)", display_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            frame_count += 1

    finally:
        # stop
        stop_flag.set()

        try:
            frame_queue.put_nowait(None)
        except:
            pass
        try:
            event_queue.put_nowait(None)
        except:
            pass

        # clean
        cap.release()
        cv2.destroyAllWindows()

        ocr_thread.join(timeout=1.0)
        poster_thread.join(timeout=1.0)

if __name__ == "__main__":
    main()