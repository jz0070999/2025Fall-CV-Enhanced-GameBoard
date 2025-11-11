# UI Overlay – Party Charades (CV Enhanced Gameboard)

## Overview
The **Party Charades UI Overlay** combines optical character recognition (OCR) and pose detection into a real-time interactive charades experience. Players draw a card, show it to the camera, and act out the word. The system reads the card using Tesseract OCR, detects gestures using MediaPipe Pose, and awards points when the correct motion is recognized within the time limit.

## Features
- Real-time OCR for reading handwritten or printed cards
- Pose detection for gesture-based gameplay
- 15-second round timer with visual feedback
- Score tracking and success/failure display
- Start screen with “Start” button and finish option
- Local FastAPI backend integration for event posting

## Architecture
- Camera: Captures live frames through OpenCV.
- OCR Recognition: Tesseract reads the drawn card from the camera center.
- Gesture Recognition: MediaPipe Pose evaluates player motion.
- Game Logic: Each recognized gesture triggers event updates and scoring.
- UI: Draws text prompts, timers, buttons, and visual feedback.

## Requirements
- Python 3.10 or newer
- Windows PowerShell (commands below assume PowerShell)
- Installed Tesseract OCR (default path: C:\Program Files\Tesseract-OCR\tesseract.exe)
- Dependencies: opencv-python, mediapipe, pytesseract, requests, numpy, fastapi, uvicorn

## One-time Setup 
```powershell
cd C:\Users\karic\Documents\GitHub\2025Fall-CV-Enhanced-GameBoard
python -m venv backbone\.venv
.\backbone\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install opencv-python mediapipe pytesseract requests numpy fastapi uvicorn
```
## Run- Backend
```
cd C:\Users\karic\Documents\GitHub\2025Fall-CV-Enhanced-GameBoard
.\backbone\.venv\Scripts\Activate.ps1
python -m uvicorn backbone.app.main:app --reload
```

## Run- UI
```
cd C:\Users\karic\Documents\GitHub\2025Fall-CV-Enhanced-GameBoard
.\backbone\.venv\Scripts\Activate.ps1
python ui_overlay_charades\party_charades_cv.py
```

## Controls and Gameplay
- Start: Click the START button on the welcome screen
- Show Card: Hold a card with the word written clearly in the center of the camera
- Act Out: Perform the matching gesture within 15 seconds
- Score: Gain +1 point for correct gestures; time out results in no score
- Finish: Click the FINISH button or press "q" to quit the game
