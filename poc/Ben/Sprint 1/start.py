import cv2
from outlineSendCoords import detect_cards

cap = cv2.VideoCapture(0)

detected = next(detect_cards(cap, show_preview=True))
print(detected)