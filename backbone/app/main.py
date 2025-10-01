from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from typing import List, Callable, Awaitable

# FastAPI Backbone Service
# - /health_check: quick status check
# - /event: POST endpoint for JSON events
# - /ws: WebSocket endpoint for live events
# Events flow through EventBus -> Consumers

app = FastAPI(title="Backbone Pipeline")

#simple in memory event bus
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

# Example consumer, justs logs events
async def log_consumer(event: dict):
    print(f"[Consumer] Received event: {event}")

# Subscribe the log consumer to the event bus
event_bus.subscribe(log_consumer)

#Health check endpoint
@app.get("/health_check", status_code=200)
async def health_check():
    return {"status": "ok"}

@app.post("/event", status_code=200)
async def publish_event(request: Request):
    event = await request.json() # Parse incoming JSON body
    await event_bus.publish(event) # Send to all subscribers
    return {"status": "event published"} # response to caller

# websocket endpoint
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            await event_bus.publish(data) # publish incoming messages to event bus
            await websocket.send_json({"echo": data})
    except WebSocketDisconnect:
        print("WebSocket disconnected")