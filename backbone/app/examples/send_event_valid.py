import requests, time, uuid

event = {
    "schemaVersion": "v1.0",
    "eventId": str(uuid.uuid4()),
    "eventType": "ocr.recognized",
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
    "module": "ocr",
    "data": {
        "recognizedText": "WIZARD",
        "confidence": 0.93
    }
}

resp = requests.post("http://127.0.0.1:8000/event", json=event)
print(resp.status_code, resp.json())