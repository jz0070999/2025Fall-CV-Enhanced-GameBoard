# UI Overlay – Duck Hunt (CV Enhanced Gameboard)

## Overview
The **Duck Hunt UI Overlay** renders an augmented reality layer over a live webcam feed using Python and OpenCV. Hand gestures are tracked with MediaPipe; a pinch (thumb + index) over the duck registers a hit, increments the score, flashes feedback, and relocates the target. A clickable **Start** button begins a **60-second** round timer.

## Features
- Real-time overlay on webcam frames (OpenCV)
- Hand tracking and pinch-gesture hit detection (MediaPipe)
- Duck-shaped target with visible rings and hit flash
- Clickable Start button; timer starts on click
- Score HUD; round ends with final score banner
- Self-contained: runs without backend changes; can later subscribe to your event bus

## Architecture
- Camera: live frames from webcam.
- Recognition: MediaPipe Hands provides landmarks.
- Game logic: pinch detection with hysteresis; hit test vs. duck center.
- UI: draws duck, crosshair, HUD, start screen, and timer.

## Requirements
- Python 3.11 (recommended for MediaPipe compatibility)
- Windows PowerShell (commands below assume PowerShell)

## One-time Setup (if you don’t already have a venv)
```powershell
cd C:\Projects\2025Fall-CV-Enhanced-GameBoard\ui_overlay_duckhunt
python -m venv .venv
.\.venv\Scripts\Activate
pip install --upgrade pip
pip install opencv-python mediapipe numpy
```

## Run

```powershell
cd C:\Projects\2025Fall-CV-Enhanced-GameBoard\ui_overlay_duckhunt
.\.venv\Scripts\Activate
python duck_hunt_overlay.py
```

## Controls and Gameplay

-Start: Click the START button with the mouse in the overlay window.

-Aim: Move your index fingertip — a crosshair follows it.

-Shoot: Pinch thumb and index together over the duck.

-Hit: The duck flashes green, score +1, then moves.

-Exit: Press Esc.
