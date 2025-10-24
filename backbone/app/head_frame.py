import numpy as np
import mediapipe as mp
import cv2

# Media Pipe uses face_landmarker.task under the hood, it reads the binary data 

# for when you want to see the numbers
def see_landmark_indices():
    """Prints the indices of the landmarks used in the MediaPipe Face Mesh."""

    # Load the FaceMesh model from MediaPipe
    mp_face_mesh = mp.solutions.face_mesh
    # Open your web camera device, device 0 means default camera
    cap = cv2.VideoCapture(0)

    # Using a with block in Python means Python will automatically call the .close() method
    # when you leave the block
    with mp_face_mesh.FaceMesh(static_image_mode = False, max_num_faces = 1) as face_mesh:
        # keep looping while the web camera is opened 
        while cap.isOpened():
            # Read one frame from the camera
            success, frame = cap.read()
            if not success:
                break

            # Convert the BGR image to RGB before processing
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Process the image and find face landmarks
            results = face_mesh.process(image_rgb)

            # If landmarks are found, draw them on the image
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    for idx, landmark in enumerate(face_landmarks.landmark):
                        # Convert the normalized landmark coordinates (0-1) into pixel coordinates
                        x = int(landmark.x * frame.shape[1])
                        y = int(landmark.y * frame.shape[0])

                        # Draw the index number at the landmark position
                        cv2.putText(frame, str(idx), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)

            # Display the image with landmarks
            cv2.imshow('MediaPipe FaceMesh - Landmark Indices', frame)

            # Break the loop if 'q' is pressed
            if cv2.waitKey(5) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    see_landmark_indices()



