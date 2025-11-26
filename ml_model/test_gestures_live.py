import cv2
import mediapipe as mp
import pickle
import numpy as np

# Load model
print("Loading model...")
with open('gesture_model.pkl', 'rb') as f:
    model = pickle.load(f)
print("Model loaded!\n")

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
    max_num_hands=2
)
mp_draw = mp.solutions.drawing_utils

capture = cv2.VideoCapture(0)

print("="*60)
print("GESTURE TESTING - Real-time Classification")
print("="*60)
print("Make gestures and watch the predictions!")
print("Press 'q' to quit\n")

CONFIDENCE_THRESHOLD = 0.70  # Lower than 0.82 for testing

while capture.isOpened():
    success, img = capture.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        # Extract landmarks (same as training)
        all_landmarks = []
        
        for hand_landmarks in results.multi_hand_landmarks[:2]:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            hand_coords = []
            for lm in hand_landmarks.landmark:
                hand_coords.extend([lm.x, lm.y, lm.z])
            all_landmarks.extend(hand_coords)
        
        # Pad with zeros if needed
        while len(all_landmarks) < 126:
            all_landmarks.append(0.0)

        # Predict
        landmarks_array = np.array(all_landmarks).reshape(1, -1)
        prediction = model.predict(landmarks_array)[0]
        probabilities = model.predict_proba(landmarks_array)[0]
        confidence = probabilities.max()
        
        # Get top 3 predictions
        top_indices = np.argsort(probabilities)[::-1][:3]
        top_predictions = [(model.classes_[i], probabilities[i]) for i in top_indices]

        # Display main prediction
        if confidence >= CONFIDENCE_THRESHOLD:
            color = (0, 255, 0)  # Green
            text = f"{prediction}: {confidence*100:.1f}%"
        else:
            color = (0, 165, 255)  # Orange
            text = f"Low Confidence: {confidence*100:.1f}%"
        
        cv2.putText(img, text, (10, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

        # Display top 3
        y_offset = 100
        cv2.putText(img, "Top 3 Predictions:", (10, y_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += 30
        
        for i, (gesture, prob) in enumerate(top_predictions, 1):
            cv2.putText(img, f"{i}. {gesture}: {prob*100:.1f}%", 
                        (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 25

    else:
        cv2.putText(img, "No hands detected", (10, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Gesture Testing", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()