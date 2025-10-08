
import os, json, argparse, sys
from jsonschema import Draft202012Validator, RefResolver

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def main():
    parser = argparse.ArgumentParser(description="Validate example events against schemas (base + 4 modules).")
    parser.add_argument("--schemas", default="schemas", help="Folder with schema files")
    parser.add_argument("--examples", default="examples", help="Folder with example event JSON files")
    args = parser.parse_args()

    # Load schemas
    base_path = os.path.join(args.schemas, "base-event.schema.json")
    card_path = os.path.join(args.schemas, "card-event.schema.json")
    ocr_path  = os.path.join(args.schemas, "ocr-event.schema.json")
    eye_path  = os.path.join(args.schemas, "eye-event.schema.json")
    llm_path  = os.path.join(args.schemas, "llm-event.schema.json")

    # Build a store for $ref resolution (assumes same folder, file-name refs)
    store = {}
    for p in [base_path, card_path, ocr_path, eye_path, llm_path]:
        uri = os.path.basename(p)
        store[uri] = load_json(p)

    def make_validator(schema_file):
        schema = load_json(schema_file)
        resolver = RefResolver(base_uri="", referrer=schema, store=store)
        return Draft202012Validator(schema, resolver=resolver)

    validators = {
        "card": make_validator(card_path),
        "ocr":  make_validator(ocr_path),
        "eye":  make_validator(eye_path),
        "llm":  make_validator(llm_path)
    }

    # Map examples to validators by eventType
    mapping = {
        "card.detected": validators["card"],
        "ocr.recognized": validators["ocr"],
        "eye.gaze": validators["eye"],
        "eye.fixation": validators["eye"],
        "eye.blink": validators["eye"],
        "llm.request": validators["llm"],
        "llm.response": validators["llm"]
    }

    ok = True
    for fname in sorted(os.listdir(args.examples)):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(args.examples, fname)
        try:
            data = load_json(path)
        except Exception as e:
            print(f"[READ ERROR] {fname}: {e}")
            ok = False
            continue

        et = data.get("eventType")
        v = mapping.get(et)
        if v is None:
            print(f"[SKIP] {fname}: unknown eventType '{et}'")
            continue

        errors = sorted(v.iter_errors(data), key=lambda e: e.path)
        if errors:
            ok = False
            print(f"[FAIL] {fname}:")
            for e in errors:
                loc = "/".join(map(str, e.path)) or "(root)"
                print(f"  - at {loc}: {e.message}")
        else:
            print(f"[OK]   {fname}")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
