import mediapipe as mp
import cv2
import numpy as np
from typing import Tuple, Optional
from tensorflow import keras
import os

class GestureRecognizer:
    """Handles hand gesture detection using MediaPipe and a trained Keras model.

    The model file is expected at:
      - Same directory as this file: gesture_model.h5
      - Fallback: original repository root ml_model/gesture_model.h5 (for backward compatibility).
    """
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.model = None
        self._load_model()

    def _load_model(self):
        candidate_paths = []
        current_dir = os.path.dirname(os.path.abspath(__file__))
        candidate_paths.append(os.path.join(current_dir, 'gesture_model.h5'))
        # Backward compatibility path: ../../ml_model/gesture_model.h5 (if file moved)
        repo_root = os.path.abspath(os.path.join(current_dir, '..', '..'))
        candidate_paths.append(os.path.join(repo_root, 'ml_model', 'gesture_model.h5'))

        for p in candidate_paths:
            if os.path.isfile(p):
                try:
                    self.model = keras.models.load_model(p)
                    print(f"[GestureRecognizer] Loaded model: {p}")
                    return
                except Exception as e:  # noqa: BLE001
                    print(f"[GestureRecognizer] Failed to load model at {p}: {e}")
        print("[GestureRecognizer] No model loaded; falling back to rule-based classification.")

    def detect_gesture(self, image_bytes: bytes) -> Tuple[Optional[str], float]:
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            return None, 0.0
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(image_rgb)
        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0]
            if self.model is not None:
                gesture, confidence = self._classify_with_ml(landmarks)
            else:
                gesture = self._classify_gesture(landmarks)
                confidence = 0.85
            return gesture, confidence
        return None, 0.0

    def _classify_with_ml(self, landmarks) -> Tuple[str, float]:
        features = []
        for lm in landmarks.landmark:
            features.extend([lm.x, lm.y, lm.z])
        features = np.array([features])
        predictions = self.model.predict(features, verbose=0)
        gun_confidence = float(predictions[0][1])
        not_gun_confidence = float(predictions[0][0])
        if gun_confidence > 0.6:
            return "gun", gun_confidence
        return "none", not_gun_confidence

    def _classify_gesture(self, landmarks) -> str:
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
        if (index_extended and thumb_extended and middle_closed and ring_closed and pinky_closed):
            return "gun"
        return "none"

    def cleanup(self):
        self.hands.close()

gesture_recognizer = GestureRecognizer()

__all__ = ["gesture_recognizer", "GestureRecognizer"]
