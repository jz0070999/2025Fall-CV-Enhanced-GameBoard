# Basic Hand Tracking PoC

Proof of Concept for MediaPipe hand tracking.

## Setup
Install dependencies:
```bash
pip install mediapipe opencv-python
```

## Usage
Run:
```bash
python hand_tracking.py
```

- Shows webcam feed with hand skeleton + handedness labels.
- Console prints index fingertip coordinates.
- Press **`q`** to exit (make sure the camera window is selected).

## Selfie Camera Note
If you are using a webcam facing you, set:
```python
SELFIE_CAMERA = True
```
in the script to correct handedness labels.

# Basic Gesture Tracking PoC

This proof of concept builds on the basic hand tracking demo.  
In addition to showing hand landmarks and handedness, it recognizes **A, B, and C** gestures in ASL using simple rule-based logic.

---

## Usage
Run:
```bash
python gesture_tracking.py
```

- Shows webcam feed with hand skeleton + handedness labels.
- Recognizes and displays gestures:
    - **A** = fist
    - **B** = open palm
    - **C** = curved hand in C shape
- Console prints detected gesture.
- Press **`q`** to exit (make sure the camera window is selected).

##Notes
- This PoC uses simple rule-based checks.
- Gestures may misclassify depending on hand position or lighting