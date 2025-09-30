import cv2 as cv
import numpy as np

cap = cv.VideoCapture(0, cv.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit("Camera not available. Close other apps using it.")

qr = cv.QRCodeDetector()

try:
    while True:
        ok, frame = cap.read()
        if not ok: break
        frame = cv.flip(frame, 1)

        # Try multi first, then single as fallback
        retval, decoded_info, points, _ = qr.detectAndDecodeMulti(frame)
        if retval and points is not None and len(decoded_info) > 0:
            for data, quad in zip(decoded_info, points):
                if quad is None: continue
                quad = quad.astype(int).reshape(-1,2)
                for i in range(4):
                    cv.line(frame, tuple(quad[i]), tuple(quad[(i+1)%4]), (0,255,0), 2)
                if data:
                    cv.putText(frame, data, (quad[0][0], quad[0][1]-10),
                               cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        else:
            data, pts, _ = qr.detectAndDecode(frame)
            if pts is not None:
                pts = pts.astype(int).reshape(-1,2)
                for i in range(4):
                    cv.line(frame, tuple(pts[i]), tuple(pts[(i+1)%4]), (0,255,0), 2)
                if data:
                    cv.putText(frame, data, (pts[0][0], pts[0][1]-10),
                               cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        cv.putText(frame, "Show a QR (q/Esc to quit)", (10, 28),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv.imshow("QR Detector", frame)
        if cv.waitKey(1) & 0xFF in (27, ord('q')):
            break
finally:
    cap.release()
    cv.destroyAllWindows()
