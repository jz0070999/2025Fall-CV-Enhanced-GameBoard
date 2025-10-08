# Recognition Pipeline Schemas and Spec Sheet

This directory contains the JSON Schemas for the recognition pipeline, example events, a validator script, and the consolidated spec sheet.

## Purpose
The schemas define a consistent structure for events emitted by different recognition modules (Card Detection, OCR, Eye Tracking, LLM). This ensures all modules produce compatible JSON data and prevents mismatches.

## Folder layout
```
  schemas/
    card-event.schema.json
    ocr-event.schema.json
    eye-event.schema.json
    llm-event.schema.json
  examples/
    card-example.json
    ocr-example.json
    eye-gaze-example.json
    eye-fixation-example.json
    llm-request-example.json
    llm-response-example.json
  validate_events.py
```

## Quick start

### Validate with Python (recommended)
```bash
cd spec
pip install jsonschema
python validate_events.py --schemas schemas --examples examples
```
You should see `[OK]` lines for each example. To hide deprecation warnings:
```bash
python -W ignore::DeprecationWarning validate_events.py --schemas schemas --examples examples
```

### Validate with Node/AJV (optional)
```bash
cd spec
npm install -g ajv-cli
ajv validate -r schemas/card-event.schema.json -d examples/card-example.json
```

## Schema summaries
- **Card schema**: `eventType = "card.detected"`, data includes `value`, `confidence`, optional `bbox`.
- **OCR schema**: `eventType = "ocr.recognized"`, data includes `recognizedText` and `confidence`.
- **Eye schema**: `eventType ∈ {"eye.gaze","eye.fixation","eye.blink"}`, data includes normalized `gazePoint`, optional `fixationDurationMs`, optional `stability`.
- **LLM schema**: `llm.request` requires `prompt`; `llm.response` requires `text`, optional `intents[]`.

## How to add or change
1. Edit the schema in `spec/schemas/`.
2. Update or add an example in `spec/examples/`.
3. Run the validator again to confirm.
4. Commit and push your branch.

