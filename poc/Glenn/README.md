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