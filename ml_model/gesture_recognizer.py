import mediapipe as mp
import cv2
import numpy as np
from typing import Tuple, Optional
from tensorflow import keras
import os
class GestureRecognizer:
    """
    Handles hand gesture detection using MediaPipe.
    Sends image to model file which trained model will make a guess as to if it was a gun or not.
    """
    def __init__(self):
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Load the trained model
        try: 
            current_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(current_dir, 'gesture_model.h5') #Full file path  
            self.model = keras.models.load_model(model_path) #Load with tensorflow-keras
            print("Trained model loaded successfully")
        except Exception as e:
            print(f"Could not load model: {e}")
            self.model = None


    def detect_gesture(self, image_bytes: bytes) -> Tuple[Optional[str], float]:
        """
        Detects hand gesture from image bytes using ML model.
        
        Args:
            image_bytes: Raw image data as bytes
            
        Returns:
            Tuple of (gesture_name, confidence_score)
            Returns (None, 0.0) if no hand detected
        """
        # Convert bytes to numpy array
        nparr = np.frombuffer(image_bytes, np.uint8)
        
        # Decode image
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return None, 0.0
        
        # Convert BGR to RGB (MediaPipe uses RGB)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process image with MediaPipe
        results = self.hands.process(image_rgb)
        
        # Check if hand was detected
        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0]
            
            # Use ML model if available, otherwise fallback to rules
            if self.model is not None:
                gesture, confidence = self._classify_with_ml(landmarks)
            else:
                gesture = self._classify_gesture(landmarks)
                confidence = 0.85
            
            return gesture, confidence
        
        return None, 0.0
    
    def _classify_with_ml(self, landmarks) -> Tuple[str, float]:
        """
        Classify gesture using the trained ML model.
        """
        # Extract features (63 values: x,y,z for 21 landmarks)
        features = []
        for lm in landmarks.landmark:
            features.extend([lm.x, lm.y, lm.z])
        features = np.array([features])  # Shape: (1, 63)
        
        # Get prediction from model
        predictions = self.model.predict(features, verbose=0)
        
        # predictions[0] = [prob_not_gun, prob_gun]
        gun_confidence = float(predictions[0][1])
        not_gun_confidence = float(predictions[0][0])
        
        # If model is >60% confident it's a gun
        if gun_confidence > 0.6:
            return "gun", gun_confidence
        else:
            return "none", not_gun_confidence
    
    def _classify_gesture(self, landmarks) -> str:
        """
        Fallback rule-based classification if model fails to load and for testing
        """
        # Your original rule-based logic
        thumb_tip = landmarks.landmark[4]
        thumb_base = landmarks.landmark[2]
        index_tip = landmarks.landmark[8]
        index_base = landmarks.landmark[5]
        middle_tip = landmarks.landmark[12]
        middle_base = landmarks.landmark[9]
        ring_tip = landmarks.landmark[16]
        ring_base = landmarks.landmark[13]
        pinky_tip = landmarks.landmark[20]
        pinky_base = landmarks.landmark[17]
        wrist = landmarks.landmark[0]
        
        index_extended = index_tip.y < index_base.y
        thumb_extended = abs(thumb_tip.x - wrist.x) > abs(thumb_base.x - wrist.x)
        middle_closed = middle_tip.y > middle_base.y
        ring_closed = ring_tip.y > ring_base.y
        pinky_closed = pinky_tip.y > pinky_base.y
        
        if (index_extended and thumb_extended and 
            middle_closed and ring_closed and pinky_closed):
            return "gun"
        
        return "none"
    
    def cleanup(self):
        """Release MediaPipe resources"""
        self.hands.close()


# Create global instance
gesture_recognizer = GestureRecognizer()