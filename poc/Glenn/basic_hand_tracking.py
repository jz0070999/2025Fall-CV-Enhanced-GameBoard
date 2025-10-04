import cv2
import mediapipe as mp

# set to False if using a world-facing camera
SELFIE_CAMERA = True

# hands module
mp_hands = mp.solutions.hands

# runs hand dection model on each frame
hands = mp_hands.Hands()

# drawing module
mp_draw = mp.solutions.drawing_utils

# opens webcam 0=default cam
# could do more cams if wanted
capture = cv2.VideoCapture(0)

# loops through reading frames if available
while True:
    success, img = capture.read()
    if not success:
        break
    # converts from BGR to RGB / opencv uses BGR mediapipe needs RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # processes the RGB image to find hands
    # results contains list of hands detected = multi_hand_landmarks 
    # and if its left or right = multi_handedness
    results = hands.process(img_rgb)


    if results.multi_hand_landmarks:
        for hand_landmarks, hand_label in zip(results.multi_hand_landmarks,
                                              results.multi_handedness):
            
            label = hand_label.classification[0].label # left or right
            score = hand_label.classification[0].score # confidence score

            if SELFIE_CAMERA:
                label = "Left" if label == "Right" else "Right"
            #21 landmarks on each hand
            #8 = index finger tip
            index_tip = hand_landmarks.landmark[8]

            # .x, .y, .z = normalized floating points
            print(f"{label} hand ({score:.2f}) index finger tip -> "
              f"x:{index_tip.x}, y:{index_tip.y}, z:{index_tip.z}")

            # draws dots and lines on hands
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # overlays handness label on video
            h, w, _ = img.shape # height, width, color channels
            wrist = hand_landmarks.landmark[0] # wrist is landmark 0
            cx, cy = int(wrist.x * w), int(wrist.y * h)
            cv2.putText(img, f"{label}", (cx - 20, cy -20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # shows current frame wiht hand landmarks
    cv2.imshow("Hand Tracking", img)

    # breaks loop when q is pressed, checks every 1ms for a key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# dont forget this in any code
# cv locks up camera during capture
# wont unlock if not released
capture.release()

# safe measure, prevent random hidden window from persisting
cv2.destroyAllWindows()

# output coords
# x 
#     0.0 = left edge
#     1.0 = right edge
# y
#     0.0 = top edge
#     1.0 = bottom edge
# z coordinate is the relative depth to the wrist node. Not a pixel space like x and y
# z < 0 if finger is closer to the camera than the wrist node
# z = 0 if finger is the same distance from camera as the wrist node
# z > 0 if finger is farther from the camera than the wrist node


# when using selfie style camera left and right handedness is flipped
# ie right hand is on left side of screen
# when using normal camera left and right handedness is correct