import json, os, uuid, datetime
from jsonschema import Draft202012Validator, RefResolver

# Base directory for schemas
BASE_DIR = os.path.dirname(__file__)
SCHEMA_DIR = os.path.join(BASE_DIR, "schemas")

def _load_json(path):
    """Load a JSON file from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# Build the schema store for $ref resolution
_schema_store = {}
for fname in os.listdir(SCHEMA_DIR):
    if fname.endswith(".json"):
        _schema_store[fname] = _load_json(os.path.join(SCHEMA_DIR, fname))

# Prebuild per-module validators
_validators = {}
for module, schema_file in {
    "card": "card-event.schema.json",
    "ocr": "ocr-event.schema.json",
    "eye": "eye-event.schema.json",
    "llm": "llm-event.schema.json",
    "gesture": "gesture-event.schema.json",
}.items():
    schema = _schema_store[schema_file]
    _validators[module] = Draft202012Validator(
        schema,
        resolver=RefResolver(base_uri="", referrer=schema, store=_schema_store)
    )

def validate_event(event: dict) -> tuple[bool, str | None]:
    """Validate an event against its module-specific JSON schema."""
    module = event.get("module")
    if not module:
        return False, "Missing 'module' field"

    validator = _validators.get(module)
    if not validator:
        return False, f"Unknown module '{module}'"

    errors = sorted(validator.iter_errors(event), key=lambda e: e.path)
    if errors:
        msg = "; ".join(f"{'/'.join(map(str, e.path)) or '(root)'}: {e.message}" for e in errors)
        return False, msg

    return True, None

def ensure_base_fields(event: dict) -> dict:
    """Ensure base schema fields (schemaVersion, eventId, timestamp) exist."""
    if "schemaVersion" not in event:
        event["schemaVersion"] = "v1.0"
    if "eventId" not in event:
        event["eventId"] = str(uuid.uuid4())
    if "timestamp" not in event:
        event["timestamp"] = datetime.datetime.utcnow().isoformat() + "Z"
    return event