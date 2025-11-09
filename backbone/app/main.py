from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect, File, UploadFile
from fastapi.responses import JSONResponse
from typing import List, Callable, Awaitable
import base64
import time
import json
from backbone.app import gaze_producer
from backbone.ml_model.gesture_recognizer import gesture_recognizer
from backbone.app.orchestrator import Orchestrator
from contextlib import asynccontextmanager

# FastAPI Backbone Service
# - /health_check: quick status check
# - /event: POST endpoint for JSON events
# - /ws: WebSocket endpoint for live events
# Events flow through EventBus -> Consumers

async def lifespan(app: FastAPI):
    # Startup logic
    await orchestrator.start()
    yield
    # shutdown logic
    # maybe add await orchestrator.queue.put(None)
    # to clear resources from queue before shutting down server
    print("[Orchestrator] Shutting down...")

app = FastAPI(title="Backbone Pipeline", lifespan=lifespan)

# simple in memory event bus


class EventBus:
    # constructor
    def __init__(self):
        self.subscribers: List[Callable[[dict], Awaitable[None]]] = []

    # method to subscribe to events
    def subscribe(self, handler: Callable[[dict], Awaitable[None]]):
        self.subscribers.append(handler)

    # method to publish events
    async def publish(self, event: dict):
        for subscriber in self.subscribers:
            await subscriber(event)

# global event bus instance
event_bus = EventBus()

# create orchestrator and subscribe it to the event bus
orchestrator = Orchestrator(event_bus)
event_bus.subscribe(orchestrator.handle_event)

# Example consumer, justs logs events
async def log_consumer(event: dict):
    print(f"[Consumer] Received event: {event}")

# Subscribe the log consumer to the event bus
event_bus.subscribe(log_consumer)

# Health check endpoint
@app.get("/health_check", status_code=200)
async def health_check():
    return {"status": "ok"}

@app.post("/event", status_code=200)
async def publish_event(request: Request):
    event = await request.json()  # Parse incoming JSON body
    await event_bus.publish(event)  # Send to all subscribers
    return {"status": "event published"}  # response to caller


# websocket endpoint
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            # publish incoming messages to event bus
            await event_bus.publish(data)
            await websocket.send_json({"echo": data})
    except WebSocketDisconnect:
        print("WebSocket disconnected")


# Rest endpoint (probably easier for testing)
@app.post("/gesture/detect")
async def detect_gesture_rest(file: UploadFile = File(...)):
    contents = await file.read()

    # Detect gesture using ML model
    gesture, confidence = gesture_recognizer.detect_gesture(contents)

    # Publish to event bus
    event = {
        "event_type": "gesture_detection",
        "gesture": gesture,
        "confidence": confidence,
        "source": "rest_test",
        "timestamp": time.time(),
    }
    await event_bus.publish(event)

    return {
        "gesture": gesture,
        "confidence": confidence,
        "detected": gesture is not None and gesture != "none",
    }

@app.websocket("/ws/gaze")
async def gaze_websocket(websocket: WebSocket):
    await websocket.accept()
    print("Client connected to gaze WebSocket")

    try:
        while True:
            # Receive JSON directly - no need for double parsing
            data = await websocket.receive_text()
            message = json.loads(data)
            # Decode base64 image to bytes
            image_bytes = base64.b64decode(message["image"])
            gaze_result = gaze_producer.detect_gaze(image_bytes)

            # Publish the gaze event (dict from make_gaze_event)
            gaze_event = gaze_producer.make_gaze_event(
                gaze_result.nx, gaze_result.ny, gaze_result.confidence
            )
            await event_bus.publish(gaze_event)
            
            # Send result back to client immediately
            response = {
                "gaze": {
                    "x": gaze_result.nx,
                    "y": gaze_result.ny,
                    "confidence": gaze_result.confidence,
                },
                "detected": not gaze_result.is_error(),
            }
            
            # Include eye landmarks if available
            if gaze_result.landmarks:
                response["landmarks"] = gaze_result.landmarks
            
            await websocket.send_json(response)
    except WebSocketDisconnect:
        print("Client disconnected from gaze WebSocket")
    except Exception as e:
        print(f"WebSocket error: {e}")
        try:
            await websocket.close()
        except Exception:
            pass


# Websocket endpoint (probably better)
@app.websocket("/ws/gesture")
async def gesture_websocket(websocket: WebSocket):
    await websocket.accept()
    print("Client connected to gesture WebSocket")

    try:
        while True:
            # Receive data from client
            data = await websocket.receive_text()
            message = json.loads(data)

            # Decode base64 image to bytes
            image_bytes = base64.b64decode(message["image"])
            gesture, confidence = gesture_recognizer.detect_gesture(image_bytes)

            # Publish to event bus
            event = {
                "event_type": "gesture_detection",
                "gesture": gesture,
                "confidence": confidence,
                "game": message.get("game", "duckhunt"),
                "timestamp": time.time(),
            }
            await event_bus.publish(event)

            # Send result back to client immediately
            response = {
                "gesture": gesture,
                "confidence": confidence,
                "detected": gesture is not None and gesture != "none",
            }
            await websocket.send_json(response)

    except WebSocketDisconnect:
        print("Client disconnected from gesture WebSocket")
    except Exception as e:
        print(f"WebSocket error: {e}")
        await websocket.close()
