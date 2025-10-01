import asyncio
import websockets
import json

async def send_ws_event():
    uri = "ws://127.0.0.1:8000/ws"
    async with websockets.connect(uri) as websocket:
        event = {"msg": "Hello from websocket"}
        await websocket.send(json.dumps(event))
        response = await websocket.recv()
        print(f"Server responded: {response}")

asyncio.run(send_ws_event())