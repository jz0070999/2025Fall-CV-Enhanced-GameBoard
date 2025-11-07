import cv2
import numpy as np
import os
import glob

NFEATURES = 1000
orb = cv2.ORB_create(nfeatures=NFEATURES)

card_dir = "poc\Ben\Sprint 1\cards"
feature_data = {}

for path in glob.glob(os.path.join(card_dir, "*.png")):
    name = os.path.splitext(os.path.basename(path))[0]
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue

    kp, des = orb.detectAndCompute(img, None)
    if des is None:
        continue

    # ⬇️ Save everything needed for later reconstruction
    feature_data[name] = {
        "keypoints": [
            (kp_i.pt, kp_i.size, kp_i.angle, kp_i.response, kp_i.octave, kp_i.class_id)
            for kp_i in kp
        ],
        "descriptors": des,
        "shape": img.shape,   # ⬅️ Add this line
    }

# Save to a single .npz file
np.savez_compressed("card_features.npz", **feature_data)
print("✅ Saved all card features to card_features.npz")
