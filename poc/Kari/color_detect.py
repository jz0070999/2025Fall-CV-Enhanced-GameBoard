import cv2 as cv
import numpy as np

# ---------- settings you can tweak ----------
MIN_AREA = 10000  # ignore blobs smaller than this (pixels)
# -------------------------------------------

def set_range(hmin, hmax, smin=120, vmin=80, smax=255, vmax=255):
    cv.setTrackbarPos("H_min","mask", hmin)
    cv.setTrackbarPos("H_max","mask", hmax)
    cv.setTrackbarPos("S_min","mask", smin)
    cv.setTrackbarPos("V_min","mask", vmin)
    cv.setTrackbarPos("S_max","mask", smax)
    cv.setTrackbarPos("V_max","mask", vmax)

def get_sliders():
    h_min = cv.getTrackbarPos("H_min","mask")
    s_min = cv.getTrackbarPos("S_min","mask")
    v_min = cv.getTrackbarPos("V_min","mask")
    h_max = cv.getTrackbarPos("H_max","mask")
    s_max = cv.getTrackbarPos("S_max","mask")
    v_max = cv.getTrackbarPos("V_max","mask")
    return h_min, s_min, v_min, h_max, s_max, v_max

cap = cv.VideoCapture(0, cv.CAP_DSHOW)   # CAP_DSHOW helps on Windows
if not cap.isOpened():
    raise SystemExit("Camera not available. Close other apps or check privacy settings.")

# UI: sliders to tune HSV thresholds
cv.namedWindow("mask")
for name in ["H_min","S_min","V_min","H_max","S_max","V_max"]:
    cv.createTrackbar(name, "mask", 0 if "min" in name else 255, 255, lambda x: None)

# start with a reasonable green range
set_range(35, 85, 120, 80)

mode = "SLIDER"   # SLIDER, GREEN, BLUE, RED
kernel = np.ones((5,5), np.uint8)

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv.flip(frame, 1)
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

        hmin, smin, vmin, hmax, smax, vmax = get_sliders()

        # build mask depending on mode
        if mode == "RED":
            # proper red uses two hue bands: [0..10] U [170..180]
            lower1 = np.array([0,   smin, vmin], np.uint8); upper1 = np.array([10,  smax, vmax], np.uint8)
            lower2 = np.array([170, smin, vmin], np.uint8); upper2 = np.array([180, smax, vmax], np.uint8)
            mask = cv.inRange(hsv, lower1, upper1) | cv.inRange(hsv, lower2, upper2)
        elif mode == "GREEN":
            # preset then still allow S/V from sliders
            lower = np.array([35,  smin, vmin], np.uint8); upper = np.array([85,  smax, vmax], np.uint8)
            mask = cv.inRange(hsv, lower, upper)
        elif mode == "BLUE":
            lower = np.array([95,  smin, vmin], np.uint8); upper = np.array([130, smax, vmax], np.uint8)
            mask = cv.inRange(hsv, lower, upper)
        else:  # SLIDER
            lower = np.array([hmin, smin, vmin], np.uint8)
            upper = np.array([hmax, smax, vmax], np.uint8)
            mask  = cv.inRange(hsv, lower, upper)

        # clean up speckles
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)

        # find and draw big blobs
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv.contourArea(cnt)
            if area < MIN_AREA:
                continue
            x,y,w,h = cv.boundingRect(cnt)
            cv.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv.putText(frame, f"area:{int(area)}", (x, y-8), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        # HUD
        cv.putText(frame, f"Mode: {mode}  (G=green, B=blue, R=red, S=slider, Q/Esc=quit)",
                   (10, 28), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv.imshow("camera", frame)
        cv.imshow("mask", mask)

        k = cv.waitKey(1) & 0xFF
        if k in (27, ord('q')): break
        if k in (ord('g'), ord('G')):
            mode = "GREEN"; set_range(35, 85, 120, 80)
        if k in (ord('b'), ord('B')):
            mode = "BLUE";  set_range(95, 130, 120, 50)
        if k in (ord('r'), ord('R')):
            mode = "RED";   set_range(0, 10, 120, 80)   # sliders still control S/V
        if k in (ord('s'), ord('S')):
            mode = "SLIDER"
finally:
    cap.release()
    cv.destroyAllWindows()

