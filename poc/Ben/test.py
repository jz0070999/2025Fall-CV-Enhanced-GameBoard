import cv2
import numpy as np
import time

# -----------------------------------
TEMPLATE_PATH = "cardback.jpg"     # image of the card you want to detect
OVERLAY_PATH  = "928.png"          # picture you want to transpose onto the card
CAM_INDEX     = 0                  # webcam index
DETECT_INTERVAL = 0.05              # seconds between full detections
MIN_MATCH_COUNT = 20               # minimum good matches to compute homography
# -----------------------------------

# load images
template = cv2.imread(TEMPLATE_PATH, cv2.IMREAD_COLOR)
overlay = cv2.imread(OVERLAY_PATH, cv2.IMREAD_UNCHANGED)
if template is None or overlay is None:
    raise SystemExit("Failed to load template or overlay. Check file paths.")

# prepare ORB detector + matcher
orb = cv2.ORB_create(nfeatures=3000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

# keypoints & descriptors from template
kp_template, des_template = orb.detectAndCompute(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), None)
h_t, w_t = template.shape[:2]
template_corners = np.float32([[0,0],[w_t,0],[w_t,h_t],[0,h_t]]).reshape(-1,1,2)

# open camera
cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    raise SystemExit("Cannot open camera")

last_detect_time = 0
last_homography = None

def alpha_blend(bg, fg, mask):
    """Blend fg into bg using mask (mask: 0..255). Return blended image."""
    # ensure float
    fg = fg.astype(float)
    bg = bg.astype(float)
    mask = mask.astype(float)/255.0
    for c in range(0,3):
        bg[:,:,c] = fg[:,:,c]*mask + bg[:,:,c]*(1-mask)
    return bg.astype(np.uint8)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    now = time.time()
    do_detect = (now - last_detect_time) >= DETECT_INTERVAL

    if do_detect:
        last_detect_time = now
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp_frame, des_frame = orb.detectAndCompute(gray, None)

        if des_frame is not None and len(kp_frame) > 5:
            matches = bf.knnMatch(des_template, des_frame, k=2)
            good = []
            for m,n in matches:
                if m.distance < 0.75 * n.distance:
                    good.append(m)

            if len(good) >= MIN_MATCH_COUNT:
                src_pts = np.float32([ kp_template[m.queryIdx].pt for m in good ]).reshape(-1,1,2)
                dst_pts = np.float32([ kp_frame[m.trainIdx].pt for m in good ]).reshape(-1,1,2)

                H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                if H is not None:
                    last_homography = H
                    projected = cv2.perspectiveTransform(template_corners, H)
                    frame = cv2.polylines(frame, [np.int32(projected)], True, (0,255,0), 2)
            else:
                last_homography = None

    if last_homography is not None:
        overlay_resized = cv2.resize(overlay, (w_t, h_t), interpolation=cv2.INTER_AREA)
        if overlay_resized.shape[2] == 4:
            alpha = overlay_resized[:,:,3]
            fg_rgb = overlay_resized[:,:,:3]
        else:
            alpha = 255 * np.ones((h_t, w_t), dtype=np.uint8)
            fg_rgb = overlay_resized

        h_f, w_f = frame.shape[:2]
        warped_fg = cv2.warpPerspective(fg_rgb, last_homography, (w_f, h_f))
        warped_alpha = cv2.warpPerspective(alpha, last_homography, (w_f, h_f))

        frame = alpha_blend(frame, warped_fg, warped_alpha)

    cv2.imshow("Card overlay", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
