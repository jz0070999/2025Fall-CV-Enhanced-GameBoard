# Basic Hand Tracking PoC

Proof of Concept for MediaPipe hand tracking.

## Setup
Install dependencies:
pip install mediapipe opencv-python

## Usage
Run:
python hand_tracking.py

- Shows webcam feed with hand skeleton + handedness labels.
- Console prints index fingertip coordinates.

## Selfie Camera Note
If you are using a webcam facing you, set:
SELFIE_CAMERA = True
in order to correct handedness labels.
