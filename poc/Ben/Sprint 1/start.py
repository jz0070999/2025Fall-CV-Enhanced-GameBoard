import cv2
from outlineSendCoords import detect_cards

cap = cv2.VideoCapture(0)

for detected in detect_cards(cap, "poc\Ben\Sprint 1\cards", show_preview=True):
    for card in detected:
        print(card)