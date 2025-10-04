# Backbone Pipeline

The Backbone Pipeline is the shared backend service that all recognition modules (OCR, tracking, eye-tracking, etc.) will connect to during development.  
It provides a FastAPI server with REST and WebSocket endpoints, plus an in-memory event bus that routes incoming events to subscribers.

---

## Setup Notes
- On **Windows**, you must **run Visual Studio Code as Administrator** before installing requirements.  
  Otherwise, pip may fail with "Access Denied" errors when writing to `C:\PythonXX\Lib\site-packages`.

- On **macOS/Linux**, no special permissions are normally required. If you see permission errors during install, prefix the pip command with `sudo`:
  ```bash
  sudo pip install -r requirements.txt
  ```

- Make sure you have **Python 3.10+** installed. (This repo was tested with Python 3.12.)

- All commands below assume your terminal is inside the `backbone/` folder.  
  Navigate there first with `cd backbone` (adjust the path if needed).

---

## Installation
1. Clone the repository using **GitHub Desktop**.

2. Open a terminal in **Visual Studio Code** and navigate to the `backbone/` folder:  
   ```powershell
   cd backbone
   ```

3. Install dependencies (run as Administrator on Windows):  
   ```powershell
   pip install -r requirements.txt
   ```
   *(On macOS/Linux, same command works in Bash.)*

   Dependencies include:
   - `fastapi` – Web framework
   - `uvicorn` – ASGI server
   - `requests` – Example client (REST)
   - `websockets` – Example client (WebSocket)

---

## Running the Server
From inside the `backbone/` folder in your terminal, run:

```powershell
python -m uvicorn app.main:app --reload
```
*(Same command in Bash on macOS/Linux.)*

- The server will start at: [http://127.0.0.1:8000](http://127.0.0.1:8000)  
- Automatic reload is enabled, so changes are picked up without restarting.

---

## Available Endpoints
- **Health Check**
  - `GET /health_check`
  - Returns: `{"status": "ok"}`

- **Publish Event (REST)**
  - `POST /event`
  - Accepts a JSON payload, publishes it to the event bus, and returns confirmation.

- **Publish Event (WebSocket)**
  - `ws://127.0.0.1:8000/ws`
  - Accepts a continuous stream of JSON payloads. Each one is published to the event bus and echoed back.

You can also view interactive API docs at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

---

## Examples
Two example clients are included under `examples/` to show how to send events into the system:

- **REST client:** `examples/send_event.py`  
  Publishes a sample JSON event over REST.

- **WebSocket client:** `examples/send_event_ws.py`  
  Publishes a sample JSON event over WebSocket.

Just open either file in VS Code and run it, or execute it from the terminal with `python`.  
The server console will show the received event.

---

## Development Notes
- The **EventBus** is an in-memory pub/sub system.  
  - Modules can publish events through REST or WebSocket endpoints.  
  - Consumers (like logging or future orchestrator logic) subscribe and receive those events.  
- A sample consumer (`log_consumer`) is included for demonstration purposes.  

Schemas for specific event types (OCR, tracking, eye-tracking) will be defined in **Sprint 1** by Kari. Once finalized, endpoints will be updated to enforce validation with Pydantic models.

---

## Next Steps
- Other teammates can start wiring their modules to `POST /event` or `ws://.../ws`.  
- Future sprints will add the orchestrator, rules engine, and game integration.