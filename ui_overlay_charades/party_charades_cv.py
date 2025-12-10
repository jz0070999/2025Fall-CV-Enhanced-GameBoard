"""
Party Charades – UI Overlay (UI-only, no local game logic)

This script:
  - Opens the webcam.
  - Connects to the backend UI WebSocket (event bus).
  - Listens for ui_update messages from GameLogic (source='game_logic').
  - Renders the latest message + score as an overlay.
  - Shows card-specific instructions when we can infer the card name.

All scoring and rules are handled in the backend GameLogic.
"""

import asyncio
import json
import threading
import time
import os
from dataclasses import dataclass

import cv2
import websockets  # pip install websockets

# ---------------- Configuration ----------------


# Load API config (server_ip + port) from config.json
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_config():
    candidates = [
        os.path.join(BASE_DIR, "config.json"),
        os.path.join(BASE_DIR, "..", "config.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, "r") as f:
                return json.load(f)
    raise FileNotFoundError("config.json not found near overlay script")

_config = load_config()
SERVER_IP = _config.get("server_ip", "127.0.0.1")
SERVER_PORT = _config.get("server_port", 8000)

# WebSocket endpoint where the event bus broadcasts UI updates
UI_WS_URL = f"ws://{SERVER_IP}:{SERVER_PORT}/ws"

WINDOW_NAME = "Party Charades (UI Only)"

# Card-specific instruction text; purely visual help for the player
CARD_INSTRUCTIONS = {
    "DEER": "DEER: Hold both hands up by your head like antlers.",
    "MOOSE": "MOOSE: Hold both hands up by your head like antlers.",
    "WIZARD": "WIZARD: Raise one arm clearly up like casting a spell.",
    "PIRATE": "PIRATE: Swing your forearm up and down like a pirate hook in front of your chest.",
    "SHARK": "SHARK: Put both hands together like a shark mouth in front of your chest.",
    "KNIGHT": "KNIGHT: Swing your arm side to side like a sword.",
}


# ---------------- UI State ----------------

@dataclass
class CharadesUIState:
    score: int = 0
    message: str = "Waiting for game logic..."
    current_card: str | None = None
    last_update_ts: float = time.time()


def _wrap_text(text: str, max_chars: int = 50):
    """Simple word-wrapping for overlay text."""
    words = text.split()
    line = []
    length = 0
    for w in words:
        if length + len(w) + (1 if line else 0) > max_chars:
            yield " ".join(line)
            line = [w]
            length = len(w)
        else:
            line.append(w)
            length += len(w) + (1 if line else 0)
    if line:
        yield " ".join(line)


# ---------------- WebSocket Listener ----------------

async def listen_for_updates(state: CharadesUIState):
    """Listen for ui_update messages from GameLogic and update state."""
    while True:
        try:
            async with websockets.connect(UI_WS_URL) as ws:
                print(f"[Charades UI] Connected. Listening for messages on {UI_WS_URL}...")
                async for raw in ws:
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue

                    if msg.get("source") != "game_logic":
                        continue
                    if msg.get("type") != "ui_update":
                        continue

                    # Update state from message
                    state.score = int(msg.get("score", state.score))
                    state.message = str(msg.get("message", state.message))
                    state.last_update_ts = time.time()

                    # Optional: if backend ever sends explicit card field, prefer that
                    card = msg.get("card")

                    # Best-effort fallback: parse from "New card: PIRATE — act it out!"
                    if not card:
                        upper = state.message.upper()
                        if upper.startswith("NEW CARD:"):
                            remainder = upper[len("NEW CARD:"):].strip()
                            # Very simple parse: take first token before dash
                            card = remainder.split("—")[0].strip().split()[0]

                    if card:
                        state.current_card = card.upper()

                    print(f"[Charades UI] {state.message} (Score: {state.score})")
        except Exception as e:
            # If connection fails, log and retry after short delay
            print(f"[Charades UI] WebSocket error: {e}. Reconnecting in 2s...")
            await asyncio.sleep(2.0)


def start_ws_listener_in_background(state: CharadesUIState):
    """Spin up the async WebSocket listener in a background thread."""
    loop = asyncio.new_event_loop()

    def runner():
        asyncio.set_event_loop(loop)
        loop.run_until_complete(listen_for_updates(state))

    t = threading.Thread(target=runner, daemon=True)
    t.start()


# ---------------- Overlay Drawing ----------------

def draw_overlay(frame, state: CharadesUIState):
    """Draw the Party Charades overlay using the current UI state."""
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

    # Score (from backend)
    cv2.putText(
        frame,
        f"Score: {state.score}",
        (w - 180, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    # Main message from backend
    y = 80
    for line in _wrap_text(state.message, max_chars=50):
        cv2.putText(
            frame,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (200, 200, 200),
            2,
            cv2.LINE_AA,
        )
        y += 30

    # Card-specific instructions (if known)
    if state.current_card:
        instr = CARD_INSTRUCTIONS.get(state.current_card.upper())
        if instr:
            for line in _wrap_text(instr, max_chars=55):
                cv2.putText(
                    frame,
                    line,
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                y += 25

    # Footer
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


# ---------------- Main ----------------

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("[Charades UI] ERROR: Could not open camera.")
        return

    state = CharadesUIState()
    start_ws_listener_in_background(state)

    cv2.namedWindow(WINDOW_NAME)
    print("[Charades UI] Started. Waiting for game logic updates...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = draw_overlay(frame, state)
        cv2.imshow(WINDOW_NAME, frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[Charades UI] Stopped.")


if __name__ == "__main__":
    main()