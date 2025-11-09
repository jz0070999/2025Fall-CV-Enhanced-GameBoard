# gaze_producer.py 
import os 
import re
import time 
import json
import argparse
import requests 
from datetime import datetime 
import uuid 

#  Configuration settings 
# The file where your gaze coordinates (nx, ny) are written
gaze_file_path = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "screen_position.txt"
)

# The backend API route that Glenn’s orchestrator is listening on
event_api_url = os.environ.get("EVENT_API_URL", "http://127.0.0.1:8000/event")

# How many times per second to send data (frames per second)
send_rate_fps = float(os.environ.get("GAZE_SEND_RATE", 15))

# Each run of your producer gets a unique session ID (helps backend keep track of who’s playing)
session_id = os.environ.get("SESSION_ID", str(uuid.uuid4()))

# Label for identifying which module this data came from
module_name = "eye"

# Helper functions

# Reads the latest gaze coordinates from the text file 
# The iris tracker keeps updating this file with something like 
# "0.52, 0.47". 
# It returns two numbers between 0 and 1 (nx, ny) representing
# the normalized gaze position on the screen.
def read_gaze_file():
    try: 
        # open the text file and read everything 
        with open(gaze_file_path, "r") as file:
            data = file.read().strip()

        # If the file is empty, stop 
        if data == "":
            print("Gaze file is empty.")
            return None
        
        # Split the data into nx and ny
        parts = data.split(",")
        if len(parts) != 2:
            print("Gaze file format is incorrect.")
            return None
        
        # Convert to float
        nx = float(parts[0])
        ny = float(parts[1])

        # Keep nx and ny between 0 and 1
        nx = max(0.0, min(1.0, nx))
        ny = max(0.0, min(1.0, ny))
        return (nx, ny)
    
    except FileNotFoundError:
        print(f"{gaze_file_path} not found. Run your iris script first.")
        return None

    except Exception as e:
        print(f"Error reading gaze file: {e}")
        return None

# Another helper function that builds the JSON event in the shape 
# that Kari's schema expects 
def make_gaze_event(nx, ny, conf):
    event = {
        "schemaVersion": "v1.0",
        "eventId": str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "module": module_name,
        "eventType": "eye.gaze",
        "data": {
            "gazePoint": {"x": nx, "y": ny}
        }
    }
    # stability is optional meaning we only add it if we have a value for it
    if conf is not None:
        event["data"]["stability"] = conf
    return event    

def post_event_to_orchestrator(event):
    """
    Post event to orchestrator with debounce protection.
    Returns True if sent, False if debounced or failed.
    """
    # Extract gaze coordinates for debounce check
    gaze_point = event.get("data", {}).get("gazePoint", {})
    nx = gaze_point.get("x")
    ny = gaze_point.get("y")
    
    if nx is None or ny is None:
        return False
    
    # Debounce check
    if not _should_send_event(nx, ny):
        # log debounced event for verification
        try:
            print(f"[gaze_producer] debounced @ {time.time():.3f} x={nx:.3f} y={ny:.3f}")
        except Exception:
            pass
        return True  # Treat as success (debounced, not an error)
    
    try:
        response_from_the_server = requests.post(
            event_api_url,
            json=event,
            headers={
                "Content-Type": "application/json",
                "X-Session-Id": session_id
            },
            # Wait up to 3 seconds for a response from the server before giving up
            timeout=3.0,
        )
        # When you send something to a server, it always replies with a status code
        # Every web server responds to requests with an HTTP status code
        # 200 means OK, everything went well
        # so 200 - 299 means success
        # 400 means client error (you did something wrong)
        # 404 means not found
        # 500 means server error 
        if 200 <= response_from_the_server.status_code < 300:
            try:
                print(f"[gaze_producer] sent @ {time.time():.3f} x={nx:.3f} y={ny:.3f} status={response_from_the_server.status_code}")
            except Exception:
                pass
            return True 
        else: 
            # This means the server answered us, but it said something went wrong.
            # response_from_the_server.status_code is a number like 404 or 500 
            # that tells us what happened 
            print("The server did not accept the event.")
            print("Status code:", response_from_the_server.status_code)
            print("Message from server:", response_from_the_server.text)
            return False

    except Exception as e:
        print("Error posting event to orchestrator:", e)
        return False

# Main loop to send at your Frames Per Second 
def main():
    print("Starting gaze producer...")
    print("Session ID:", session_id)
    print("Reading from:", gaze_file_path)
    print("Posting to:", event_api_url)
    print("FPS:", send_rate_fps)

    interval = 1.0 / max(1e-9, send_rate_fps)
    while True:
        reading = read_gaze_file()
        if reading is None:
            time.sleep(min(interval * 2, 1.0))
            continue

        nx, ny, conf = reading
        event = make_gaze_event(nx, ny, conf)
        ok = post_event_to_orchestrator(event)
        if not ok:
            # brief pause if server unhappy; then keep trying
            time.sleep(min(interval * 2, 1.0))

        time.sleep(interval)

if __name__ == "__main__":
    main()