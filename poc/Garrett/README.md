# OCR Proof of Concept (work in progress)

This module uses **Tesseract** and **OpenCV** to detect card text from a live camera feed. It stabilizes detections across multiple frames, draws bounding boxes around recognized words, and publishes a JSON event to the Backbone server.

---

## What This Module Does

- Reads webcam input and performs live OCR
- Filters out unstable text (requires repeated detection)
- Draws bounding boxes with confidence scores
- Sends a JSON event to `POST /event` when a card is recognized
- Includes a mapped **game action** in each event (so the engine can react later)

---

## JSON Event Sent to Backbone

{
  "eventType": "card",
  "value": "WIZARD",
  "action": "cast_spell",
  "confidence": 83.0,
  "bbox": {"x": 2, "y": 208, "w": 185, "h": 38},
  "countInWindow": 3,
  "source": "ocr-demo",
  "schemaVersion": 1,
  "timestamp": 1760916658.33
}

---

Requirements:
- Python  
- OpenCV
- Pytesseract  
- Tesseract OCR installed and added to PATH  
  - (or edit this line in the code to your path: pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe")

How to Run:
1. Clone the repo and go to this folder
2. Install dependencies from above
3. Click run/ or in terminal: "python OCRDemo.py"
