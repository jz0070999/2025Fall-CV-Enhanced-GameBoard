import cv2 as cv
import numpy as np
import time

# Known labels -> (nice text, BGR color). Add more here anytime.
KNOWN = {
    "RED_DRAGON":     ("Red Dragon",     (0,   0, 255)),
    "GREEN_TREE":     ("Green Tree",     (0, 200,   0)),
    "PURPLE_CASTLE":  ("Purple Castle",  (180, 0, 180)),
    "YELLOW_FLOWER":  ("Yellow Flower",  (0, 255, 255)),
    "BLUE_CAR":       ("Blue Car",       (255,  0,   0)),
}

# If a QR isn't in KNOWN, try to infer a color from words in the text
INFER = {
    "RED":    (0, 0, 255),
    "GREEN":  (0, 200, 0),
    "BLUE":   (255, 0, 0),
    "PURPLE": (180, 0, 180),
    "YELLOW": (0, 255, 255),
    "ORANGE": (0,165,255),
    "PINK":   (203,192,255),
    "BLACK":  (0,0,0),
    "WHITE":  (255,255,255),
}

STABLE_FRAMES = 3   # must see the same QR this many frames to confirm
COOLDOWN_S    = 1.0 # minimum seconds between confirmations

# optional beep on Windows
try:
    import winsound
    def ding(): winsound.Beep(880,120)
except Exception:
    def ding(): pass

def label_and_color(raw: str):
    if not raw:
        return "Unknown", (255,255,255)
    if raw in KNOWN:
        return KNOWN[raw]
    up = raw.upper()
    for word, color in INFER.items():
        if word in up:
            # nice-case the text a bit
            return raw.replace("_"," ").title(), color
    return raw.replace("_"," ").title(), (255,255,255)

def draw_near_quad(frame, quad, text, color):
    quad_i = quad.astype(int).reshape(-1,2)
    cv.polylines(frame, [quad_i], True, color, 2)
    # place text above the top-most corner
    top_idx = np.argmin(quad_i[:,1])
    tx, ty = quad_i[top_idx]
    ty = max(ty - 10, 20)
    (tw, th), _ = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x0, y0 = max(0, tx - 4), max(0, ty - th - 6)
    cv.rectangle(frame, (x0, y0), (x0+tw+8, y0+th+10), (0,0,0), -1)
    cv.putText(frame, text, (x0+4, y0+th+2), cv.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

def main():
    cap = cv.VideoCapture(0, cv.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit("Camera not available. Close other apps using it.")

    qrd = cv.QRCodeDetector()

    last = None
    seen = 0
    last_confirm_t = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            frame = cv.flip(frame, 1)

            any_drawn = False
            label = None

            # try multi first
            got, infos, quads, _ = qrd.detectAndDecodeMulti(frame)
            if got and quads is not None and len(infos) > 0:
                for data, quad in zip(infos, quads):
                    if quad is None: continue
                    data = (data or "").strip()
                    nice, color = label_and_color(data if data else "Unknown")
                    draw_near_quad(frame, quad, nice, color)
                    any_drawn = True
                    if data and label is None:
                        label = data.strip()
            else:
                data, pts, _ = qrd.detectAndDecode(frame)
                if pts is not None:
                    nice, color = label_and_color((data or "").strip() or "Unknown")
                    draw_near_quad(frame, pts, nice, color)
                    any_drawn = True
                    label = (data or "").strip()

            # simple confirmation (stability + cooldown)
            if label:
                if label == last:
                    seen += 1
                else:
                    last = label
                    seen = 1
            else:
                last = None
                seen = 0

            now = time.time()
            if last and seen >= STABLE_FRAMES and (now - last_confirm_t) > COOLDOWN_S:
                nice, _ = label_and_color(last)
                print(f"Confirmed: {nice}")
                last_confirm_t = now
                ding()

            # HUD
            cv.putText(frame, "Show a QR (Q/Esc to quit)", (10, 28),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            if label:
                cv.putText(frame, f"Reading {seen}/{STABLE_FRAMES}", (10, 60),
                           cv.FONT_HERSHEY_SIMPLEX, 0.7, (200,255,200), 2)
            elif not any_drawn:
                cv.putText(frame, "— waiting —", (10, 60),
                           cv.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)

            cv.imshow("QR Confirm", frame)
            if cv.waitKey(1) & 0xFF in (27, ord('q')):
                break
    finally:
        cap.release()
        cv.destroyAllWindows()

if __name__ == "__main__":
    main()
