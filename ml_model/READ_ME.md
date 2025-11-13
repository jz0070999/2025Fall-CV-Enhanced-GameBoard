# Gesture Recognition Client

## Overview
Real-time gesture recognition system that streams hand gesture classifications to the game server via WebSocket. Uses MediaPipe for hand detection and a trained Random Forest classifier to recognize gestures.

## Features
- Real-time hand tracking using MediaPipe
- Gesture classification with confidence scoring
- WebSocket streaming to game server
- Visual feedback with on-screen gesture display
- Cooldown mechanism to prevent gesture spam

## Architecture

```
Camera Feed
    ↓
MediaPipe Hand Detection
    ↓
ML Model (Random Forest Classifier)
    ↓
Event Builder (JSON Schema)
    ↓
WebSocket Client
    ↓
Game Server (/ws/gesture endpoint)
    ↓
GameLogic Event Handler
```

## Setup

### Prerequisites
- Python 3.12
- Webcam
- Virtual environment activated

### Install Dependencies

```bash
pip install opencv-python mediapipe numpy websockets
```

### Required Files
- `gesture_model.pkl` - Trained ML model (must be in ml_model directory)
- `eventbuilder.py` - JSON schema builder
- `gesture_websocket_client.py` - Main client script

## Usage

### 1. Start Game Server

```bash
cd backbone/app
uvicorn main:app --reload
```

Wait for: `INFO: Uvicorn running on http://127.0.0.1:8000`

### 2. Start Gesture Client

```bash
cd ml_model
python gesture_websocket_client.py
```

### 3. Expected Output

```
Loading model...
Model loaded!
[WebSocket] Connected to ws://localhost:8000/ws/gesture

[System] Starting gesture recognition...
Press 'q' to quit
```

Camera window opens showing webcam feed with hand tracking.

### 4. Play!
- Make finger gun gesture 👉
- Client logs: `[WebSocket] Sent: FingerGun (confidence: 1.00)`
- Server logs: `[GameLogic] SHOT FIRED! +20 points`
- Press 'q' to quit

## Supported Gestures

Currently trained gestures:
- **FingerGun** - Index finger extended, thumb up (triggers shot in game)
- **None** - No gesture or low confidence detection

## Configuration

### WebSocket URL

```python
WEBSOCKET_URL = "ws://localhost:8000/ws/gesture"
```

### Confidence Threshold

```python
CONFIDENCE_THRESHOLD = 0.82  # Minimum confidence to register gesture
```

### Cooldown Between Gestures

```python
SEND_COOLDOWN = 0.5  # Seconds between gesture sends
```

### Camera Index

```python
capture = cv2.VideoCapture(0)  # Change to 1, 2 for different cameras
```

## Event Schema

Gestures are sent as JSON events:

```json
{
  "source": "orchestrator",
  "schemaVersion": "v1.0",
  "eventId": "550e8400-e29b-41d4-a716-446655440000",
  "eventType": "llm_response",
  "timestamp": "2025-11-13T21:17:10.994051Z",
  "module": "llm",
  "data": {
    "text": "FingerGun",
    "intents": [
      {
        "name": "FingerGun",
        "score": 0.95,
        "slots": {}
      }
    ]
  }
}
```

## Troubleshooting

### Camera doesn't open
- Try different camera index: Change `0` to `1` or `2`
- Check camera permissions
- Close other apps using the camera

### Connection refused
Make sure game server is running first:

```bash
cd backbone/app
uvicorn main:app --reload
```

### Gesture not detected
- Hand may be too far/close to camera
- Poor lighting conditions
- Confidence below threshold
- Cooldown period active (wait 0.5s)

### Model file not found
Make sure you're running from ml_model directory:

```bash
cd ml_model
python gesture_websocket_client.py
```

## Technical Details

### MediaPipe Hand Landmarks
Uses 21 hand landmarks (63 features: x, y, z per landmark)

### ML Model
- Type: Random Forest Classifier
- Input: 63 features (21 landmarks × 3 coordinates)
- Output: Gesture class with confidence scores

### Performance
- Latency: ~30ms per frame
- FPS: ~30 FPS
- Network: <1KB per gesture event

## Future Enhancements
- Add more gesture types
- Gesture smoothing to reduce jitter
- Two-hand gesture support
- Configurable gesture mappings
