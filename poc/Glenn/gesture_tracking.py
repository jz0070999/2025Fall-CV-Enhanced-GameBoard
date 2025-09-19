import cv2
import mediapipe as mp

SELFIE_CAMERA = True

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils
capture = cv2.VideoCapture(0)

while True:
    success, img = capture.read()
    if not success:
        break

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks, hand_label in zip(results.multi_hand_landmarks,
                                              results.multi_handedness):
            
            label = hand_label.classification[0].label
            score = hand_label.classification[0].score

            if SELFIE_CAMERA:
                label = "Left" if label == "Right" else "Right"

            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            h, w, _ = img.shape
            wrist = hand_landmarks.landmark[0]
            cx, cy = int(wrist.x * w), int(wrist.y * h)
            cv2.putText(img, f"{label}", (cx - 20, cy -20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            a = True
            for tip, pip in zip([8, 12, 16, 20], [6, 10, 14, 18]): #denotes index, middle, ring, pinky fingers tip and pip 
                if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y: #if tip is above pip, finger is not curled
                    a = False
                    break
            if a:
                print(f"{label} hand -> Gesture: A")
                cv2.putText(img, "A", (cx - 20, cy - 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

            b = True
            for tip, pip in zip([8, 12, 16, 20],  [6, 10, 14, 18]): 
                if hand_landmarks.landmark[tip].y > hand_landmarks.landmark[pip].y: #if tip is lower than pip, finger is not extended
                    b = False
                    break
            if b:
                print(f"{label} hand -> Gesture: B")
                cv2.putText(img, "B", (cx - 20, cy - 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)

            c = True
            for tip, pip in zip([8, 12, 16, 20], [6, 10, 14, 18]): 
                tip_y = hand_landmarks.landmark[tip].y
                pip_y = hand_landmarks.landmark[pip].y

                # if tip is alot higher than pip = straight
                # if tip is alot lower than pip = curled
                if tip_y < pip_y - 0.05 or tip_y > pip_y + 0.05: 
                    c = False
                    break

            thumb_tip = hand_landmarks.landmark[4]
            index_tip = hand_landmarks.landmark[8]

            thumb_position_ok = False
            if label == "Right":
                thumb_position_ok = thumb_tip.x > index_tip.x
            else:
                thumb_position_ok = thumb_tip.x < index_tip.x

            if c and thumb_position_ok:
                print(f"{label} hand -> Gesture: C")
                cv2.putText(img, "C", (cx - 20, cy - 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)


    cv2.imshow("Gesture Tracking", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()