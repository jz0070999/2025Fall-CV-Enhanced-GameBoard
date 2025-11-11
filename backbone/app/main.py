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
from backbone.app.game_logic import GameLogic

# FastAPI Backbone Service
# - /health_check: quick status check
# - /event: POST endpoint for JSON events
# - /ws: WebSocket endpoint for live events
# Events flow through EventBus -> Consumers

class WebSocketManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"[WebSocketManager] Client connected. Total: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            print(f"[WebSocketManager] Client disconnected. Total: {len(self.active_connections)}")

    async def broadcast(self, message: dict):
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception as e:
                print(f"[WebSocketManager] Error sending message: {e}")
                disconnected.append(connection)
        for conn in disconnected:
            self.disconnect(conn)

async def lifespan(app: FastAPI):
    # Startup logic
    await orchestrator.start()
    await game_logic.start()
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
ws_manager = WebSocketManager()

# create orchestrator and subscribe it to the event bus
orchestrator = Orchestrator(event_bus)
game_logic = GameLogic(event_bus)
event_bus.subscribe(orchestrator.handle_event)
event_bus.subscribe(game_logic.handle_event)

async def websocket_broadcaster(event: dict):
    if event.get("type") == "ui_update":
        await ws_manager.broadcast(event)

event_bus.subscribe(websocket_broadcaster)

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
    await ws_manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_json()
            # publish incoming messages to event bus
            await event_bus.publish(data)
            await websocket.send_json({"echo": data})
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception as e:
        print(f"[WebSocket] Error: {e}")
        ws_manager.disconnect(websocket)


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
    finally:
        try:
            await websocket.close()
        except Exception as e:
            print("Error closing WebSocket:", e)
            pass
