import cv2
import time
from outlineSendCoords import detect_card

cap = cv2.VideoCapture(0)

detected = detect_card(cap, show_preview=True)
print(detected)