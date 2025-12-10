import cv2
import mediapipe as mp
import pickle
import numpy as np
import asyncio
import os
import json
import time
import requests
from event_builder import build_gesture_event  # Import your event builder

# Base directory for this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load API config (server_ip + port) from config.json
def load_config():
    candidates = [
        os.path.join(BASE_DIR, "config.json"),
        os.path.join(BASE_DIR, "..", "config.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, "r") as f:
                return json.load(f)
    raise FileNotFoundError("config.json not found near gesture script")

_config = load_config()
SERVER_IP = _config.get("server_ip", "127.0.0.1")
SERVER_PORT = _config.get("server_port", 8000)

# Configuration
API_BASE = f"http://{SERVER_IP}:{SERVER_PORT}"
CONFIDENCE_THRESHOLD = 0.82
MODEL_PATH = os.path.join(BASE_DIR, "gesture_model.pkl")
session = requests.Session()

def post_event(event: dict) -> bool:
    """
    Send a single gesture event to POST /event.
    Returns True if the server responded OK, else False.
    """
    try:
        resp = session.post(f"{API_BASE}/event", json=event, timeout=0.5)
        resp.raise_for_status()
        return True
    except requests.RequestException as e:
        print(f"[Gesture] POST /event failed: {e}")
        return False

class GestureWebSocketClient:
    def __init__(self):
        # Load trained model
        print("Loading model...")
        with open(MODEL_PATH, 'rb') as f:
            self.model = pickle.load(f)
        print("Model loaded!")
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
    
    def classify_gesture(self, hand_landmarks):
        """
        Classify gesture from hand landmarks
        Returns: (gesture_name, confidence)
        """
        # Extract landmarks
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.extend([lm.x, lm.y, lm.z])
        
        # Predict
        # Pad landmark vector to 126 features (model input size)
        while len(landmarks) < 126:
            landmarks.append(0.0)

        landmarks_array = np.array(landmarks).reshape(1, -1)

        prediction = self.model.predict(landmarks_array)[0]
        confidence = self.model.predict_proba(landmarks_array).max()
        
        # Filter low confidence
        if confidence < CONFIDENCE_THRESHOLD:
            return "None", confidence
        
        return prediction, confidence
    
    async def send_gesture_event(self, gesture, confidence, hand_landmarks):
        """Send gesture event to server via HTTP POST /event"""
        try:
            # Index finger tip (landmark 8)
            index_finger = hand_landmarks.landmark[8]
            hand_position = {
                "x": float(index_finger.x),
                "y": float(index_finger.y),
                "z": float(index_finger.z),
            }

            event = build_gesture_event(gesture, float(confidence), hand_position)

            if post_event(event):
                print(f"[Gesture] Sent: {gesture} (confidence: {confidence:.2f})")
            else:
                print(f"[Gesture] Failed to send: {gesture}")

        except Exception as e:
            print(f"[Gesture] Error building/sending event: {e}")
    
    async def run(self):
        """Main processing loop"""
        # Open camera
        capture = cv2.VideoCapture(1)
        print("\n[System] Starting gesture recognition...")
        print("Press 'q' to quit\n")
        
        last_gesture = None
        last_send_time = 0
        SEND_COOLDOWN = 0.5  # Don't spam - send max once per 0.5 seconds
        
        try:
            while capture.isOpened():
                success, img = capture.read()
                if not success:
                    break
                
                # Convert to RGB for MediaPipe
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                results = self.hands.process(img_rgb)
                
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        # Draw landmarks on frame
                        self.mp_draw.draw_landmarks(
                            img, 
                            hand_landmarks, 
                            self.mp_hands.HAND_CONNECTIONS
                        )
                        
                        # Classify gesture
                        gesture, confidence = self.classify_gesture(hand_landmarks)
                        
                        # Display on frame
                        h, w, _ = img.shape
                        wrist = hand_landmarks.landmark[0]
                        cx, cy = int(wrist.x * w), int(wrist.y * h)
                        
                        color = (0, 255, 0) if gesture == "FingerGun" else (255, 255, 0)
                        cv2.putText(
                            img, 
                            f"{gesture} ({confidence*100:.1f}%)", 
                            (cx - 50, cy - 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 
                            0.8, 
                            color, 
                            2
                        )
                        
                        # Send to server (with cooldown to avoid spam)
                        current_time = time.time()
                        if (gesture != "None" and 
                            gesture != last_gesture and 
                            current_time - last_send_time > SEND_COOLDOWN):

                            await self.send_gesture_event(gesture, confidence, hand_landmarks)
                            last_gesture = gesture
                            last_send_time = current_time
                
                # Show frame
                cv2.imshow("Gesture Recognition", img)
                
                # Break on 'q'
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                # Small async delay
                await asyncio.sleep(0.01)
        
        finally:
            capture.release()
            cv2.destroyAllWindows()
            print("\n[Gesture] Stopped")


# Run the client
if __name__ == "__main__":
    client = GestureWebSocketClient()
    asyncio.run(client.run())