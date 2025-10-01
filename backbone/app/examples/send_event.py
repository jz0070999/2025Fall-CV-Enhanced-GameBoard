import requests

event = {"msg": "Hello from sprint 1"}
resp = requests.post("http://127.0.0.1:8000/event", json=event)
print(f"Response: {resp.status_code}, {resp.json()}")