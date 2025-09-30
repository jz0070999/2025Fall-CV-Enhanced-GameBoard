import cv2
import numpy as np
import os


script_dir = os.path.dirname(os.path.abspath(__file__))

# -----------------------------
# Utility: Alpha blending
# -----------------------------
def alpha_blend(bg, fg, alpha):
    """Blend foreground onto background using alpha mask."""
    mask = alpha.astype(float) / 255.0
    inv_mask = 1.0 - mask

    for c in range(3):
        bg[:,:,c] = (mask * fg[:,:,c] + inv_mask * bg[:,:,c]).astype(np.uint8)
    return bg

# -----------------------------
# Setup ORB + Matcher
# -----------------------------
orb = cv2.ORB_create(nfeatures=1500)
bf = cv2.BFMatcher(cv2.NORM_HAMMING)

# -----------------------------
# Load cards + overlays
# -----------------------------
cards_to_track = [
    {
        "name": "pokemon",
        "template": cv2.imread(os.path.join(script_dir,"pokemonCardback.jpg")),
        "overlay": cv2.imread(os.path.join(script_dir,"928.png"), cv2.IMREAD_UNCHANGED)
    },
    {
        "name": "magic",
        "template": cv2.imread(os.path.join(script_dir,"magicCardback.jpg")),
        "overlay": cv2.imread(os.path.join(script_dir,"magic.png"), cv2.IMREAD_UNCHANGED)
    },
    {
        "name": "cosmoem",
        "template": cv2.imread(os.path.join(script_dir,"solageo.png")),
        "overlay": cv2.imread(os.path.join(script_dir,"Cosmoem.png"), cv2.IMREAD_UNCHANGED)
    },
    {
        "name": "magic",
        "template": cv2.imread(os.path.join(script_dir,"cherubi.jpg")),
        "overlay": cv2.imread(os.path.join(script_dir,"cherrim.png"), cv2.IMREAD_UNCHANGED)
    }
]

# Precompute descriptors + corners
for card in cards_to_track:
    gray_temp = cv2.cvtColor(card["template"], cv2.COLOR_BGR2GRAY)
    kp, des = orb.detectAndCompute(gray_temp, None)
    card["kp"] = kp
    card["des"] = des
    h, w = card["template"].shape[:2]
    card["corners"] = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)

MIN_MATCH_COUNT = 15  # tweak this

# -----------------------------
# Video Capture
# -----------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kp_frame, des_frame = orb.detectAndCompute(gray, None)

    if des_frame is None:
        cv2.imshow("Multi Card Detection", frame)
        if cv2.waitKey(1) == 27:  # ESC
            break
        continue

    for card in cards_to_track:
        matches = bf.knnMatch(card["des"], des_frame, k=2)

        good = []
        for m_n in matches:
            if len(m_n) == 2:
                m, n = m_n
                if m.distance < 0.75 * n.distance:
                    good.append(m)

        if len(good) >= MIN_MATCH_COUNT:
            src_pts = np.float32([card["kp"][m.queryIdx].pt for m in good]).reshape(-1,1,2)
            dst_pts = np.float32([kp_frame[m.trainIdx].pt for m in good]).reshape(-1,1,2)

            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            if H is not None:
                # Overlay
                h_t, w_t = card["template"].shape[:2]
                overlay_resized = cv2.resize(card["overlay"], (w_t, h_t))

                if overlay_resized.shape[2] == 4:
                    alpha = overlay_resized[:,:,3]
                    fg_rgb = overlay_resized[:,:,:3]
                else:
                    alpha = 255*np.ones((h_t, w_t), dtype=np.uint8)
                    fg_rgb = overlay_resized

                h_f, w_f = frame.shape[:2]
                warped_fg = cv2.warpPerspective(fg_rgb, H, (w_f, h_f))
                warped_alpha = cv2.warpPerspective(alpha, H, (w_f, h_f))

                frame = alpha_blend(frame, warped_fg, warped_alpha)

                # Draw outline
                projected = cv2.perspectiveTransform(card["corners"], H)
                frame = cv2.polylines(frame, [np.int32(projected)], True, (0,255,0), 2)
                cv2.putText(frame, card["name"], tuple(np.int32(projected[0][0])),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Multi Card Detection", frame)
    if cv2.waitKey(1) == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
