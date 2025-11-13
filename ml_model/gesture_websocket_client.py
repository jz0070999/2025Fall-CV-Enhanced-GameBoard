import cv2
import mediapipe as mp
import pickle
import numpy as np
import asyncio
import websockets
import json
import time

# Configuration
WEBSOCKET_URL = "ws://localhost:8000/ws/gesture"
CONFIDENCE_THRESHOLD = 0.82

class GestureWebSocketClient:
    def __init__(self):
        # Load trained model
        print("Loading model...")
        with open('gesture_model.pkl', 'rb') as f:
            self.model = pickle.load(f)
        print("Model loaded!")
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # WebSocket connection
        self.websocket = None
        
    async def connect(self):
        """Connect to WebSocket server"""
        try:
            self.websocket = await websockets.connect(WEBSOCKET_URL)
            print(f"[WebSocket] Connected to {WEBSOCKET_URL}")
        except Exception as e:
            print(f"[WebSocket] Connection failed: {e}")
            raise
    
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
        landmarks_array = np.array(landmarks).reshape(1, -1)
        prediction = self.model.predict(landmarks_array)[0]
        confidence = self.model.predict_proba(landmarks_array).max()
        
        # Filter low confidence
        if confidence < CONFIDENCE_THRESHOLD:
            return "None", confidence
        
        return prediction, confidence
    
    def create_event(self, gesture, confidence, hand_landmarks):
        """
        Create event in the format GameLogic expects
        """
        # Get index finger tip position (landmark 8)
        index_finger = hand_landmarks.landmark[8]
        
        return {
            "source": "orchestrator",  # GameLogic filters for this
            "module": "gesture",       # GameLogic will route to gesture handler
            "data": {
                "gesture_type": gesture,
                "confidence": float(confidence),
                "hand_position": {
                    "x": float(index_finger.x),
                    "y": float(index_finger.y),
                    "z": float(index_finger.z)
                },
                "timestamp": time.time()
            }
        }
    
    async def send_gesture_event(self, event):
        """Send gesture event to server"""
        if not self.websocket:
            print("[WebSocket] Not connected!")
            return
        
        try:
            await self.websocket.send(json.dumps(event))
            gesture = event['data']['gesture_type']
            confidence = event['data']['confidence']
            print(f"[WebSocket] Sent: {gesture} (confidence: {confidence:.2f})")
        except Exception as e:
            print(f"[WebSocket] Send failed: {e}")
    
    async def run(self):
        """Main processing loop"""
        # Connect to WebSocket
        await self.connect()
        
        # Open camera
        capture = cv2.VideoCapture(0)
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
                            
                            event = self.create_event(gesture, confidence, hand_landmarks)
                            await self.send_gesture_event(event)
                            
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
            if self.websocket:
                await self.websocket.close()
                print("\n[WebSocket] Connection closed")


# Run the client
if __name__ == "__main__":
    client = GestureWebSocketClient()
    asyncio.run(client.run())