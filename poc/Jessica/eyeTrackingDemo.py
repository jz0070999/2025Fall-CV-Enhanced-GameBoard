# load python's time module and OpenCV (python package called cv2)
import time
import cv2

# the blue dot in this program is my live stare/gaze signal !!
# Parameters
# Tells OpenCV to open the default camera (0)
CAM_INDEX = 0
# Tells OpenCV how much to reduce the size of the dection window
# value of 1.2 means reduce to 1/1.2 = 83% of original size
SCALE_FACTOR = 1.2
# Min neighbors is basically how many times the detector has to see
# the same eye in almost the same spot before it considers it really being there
# a number like 5 means it has to see the eye 5 times
MIN_NEIGHBORS = 5
# Number of consective frames with no eyes dtected, if no eyes are detected the program assumes that you blinked
BLINK_FRAMES = 4
# blue dot = tracked eye position Because the screen is split into three regions (left, center, right) MARGIN_FRAC makes a buffer zone
# on each side of the dividers so that small eye movements don't cause the selection to jump around
MARGIN_FRAC = 0.07  # 7% dead-zone around dividers
# Dwell seconds is how long you have to hold your gaze in one of the three regions before it counts as a "click"
STARE_SECONDS = 1.0
# Smooth alpha is a smoothing factor for the blue dot
# 0.3 means 30 percent of the new position
# The camera takes a lot of pictures every second and in every
# picture the program guesses the position of eye eye (the blue dot)
# but the eye shakes a little, so the program mixes 30 percent of the newest guesses
# and 70 percent of the eye's previous position
SMOOTH_ALPHA = 0.3
# The names of the three buttons at the bottom of the screen
MENU_ITEMS = ["Home", "Settings", "Start"]

# Turn on the default camera
cap = cv2.VideoCapture(CAM_INDEX)
# Opens the haarcascade_eye.xml file that already knows what the eyes look like
# eye_cascade variable can spot the eyes inside of each picture frame
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
# For each picture frame:
#   1. Find the center of each eye.
#   2. Take only the x-values (left–right positions) of those centers.
#   3. Average those x-values to get the eyes’ overall horizontal position
avg_horizontal_position_of_eyes = None
# The menu section the the eyes are currently pointing at (left, center, right)
current_menu_section = None
# time when the eyes first started looking at the current menu section
section_start_time = None
# counts the number of picture frames in a row the program cannot
# see any eyes
blink_frame_count = 0
smoothed_horizontal_eye_position = None


# def is the start of a function in python
# x is the blue dot's left-right position
# width is the width of the whole picture frame
# prev_region is the menu section the eyes were looking at in the previous frame, pass in the value of
# prev_region
def pick_region_with_margin(x, width, prev_region=None):
    # take the width of the picture frame and divide it into 3
    third = width // 3
    # margin is a small buffer zone around the dividers
    margin = int(width * MARGIN_FRAC)
    # x-position of the first divider line
    first_divider_x = third
    # x-position of the second divider line
    second_divider_x = 2 * third

    # creating 4 measuring marks and saving them in variables
    # For each divider line we want a buffer strip
    # For each divider line we calculate the left edge (min) and the right edge (max)
    left_dead_min, left_dead_max = first_divider_x - margin, first_divider_x + margin
    right_dead_min, right_dead_max = (
        second_divider_x - margin,
        second_divider_x + margin,
    )

    # The left_dead_min and the left_dead_max are the two edges of the left buffer strip
    # Determining if blue dot's number is greater than or equal to the left edge of the buffer strip
    # and less than or equal to the right edge of the buffer strip
    if left_dead_min <= x <= left_dead_max or right_dead_min <= x <= right_dead_max:
        # return the value stored in prev_region
        return prev_region

    # The webcamera or picture frame is a big rectangle that is split into three equal sections
    # It is split into three equal sections (left, center, right)
    # third is the width of one section
    # The program knowns the blue dot's x-position
    # If the blue dot's x-position is less than one-third, means the dot is in the left section
    if x < third:
        return "left"
    # If the blue dot's position is less than two-thirds of the length of the picture frame, means
    # the dot is in the center section
    elif x < 2 * third:
        return "center"
    # If it is not in the first or second section, it must be in the right section
    else:
        return "right"


# defining a function called section_to_index
# inside it create a little dictionary, when you call the function it matches the word to a number
def section_to_index(section):
    # [section] means look up this key in the dictionary
    return {"left": 0, "center": 1, "right": 2}[section]


# stare_fill is a number that shows how close you are to selecting the menu item by staring at it
def draw_menu(picture_frame, active_menu_index, stare_fill):
    # get the height and width of the picture frame
    # When you grab a picture frame from a webcamera, Python stores it as a grid of pixels
    # picture_frame.shape tells you the size of the grid
    # [:2] is Python's way of slicing a list
    # the colon : means take a slice, the number 2 means stop before index 2
    # So all [:2] does it take the first two numbers from the list and ignore the rest
    height, width = picture_frame.shape[:2]

    # take the width of the picture frame and divide it into 3 sections
    third = width // 3

    # MENU_ITEMS is a Python list ["Home", "Settings", "Start"]
    # Python has a helper function called enimerate that does counting for you so
    # Python automatically gives you the index number of each item in the list

    for i, label in enumerate(MENU_ITEMS):
        # x0 is the left edge of the slice, x1 is the right edge of the slice
        # Python lets you set both in one line meaning you can give two variables their values at the
        # same time by separating things with a comma
        # enumerate gives you i (the count) and the name of the menu item
        x0, x1 = i * third, (i + 1) * third
        # Make the top of the button sit 120 pixels above the bottom of the screen
        # Make the bottom of the button sit 20 pixels above the very bottom edge of the screen
        y0, y1 = height - 120, height - 20

        # RGB is the way computers describe colors using three numbers: Red, Green, Blue BUT
        # OpenCV uses BGR order: Blue, Green, Red

        # The numbers can go from 0 to 255.
        color = (80, 80, 80)
        # sets how thick the outline (the border line) of the button will be
        thick = 2

        # if the eyes are looking at this menu item
        if i == active_menu_index:
            # change the border color to bright yellow
            color = (0, 215, 255)
            # make the border thicker
            thick = 3
            # x0 is the left edge of the slice, x1 is the right edge of the slice
            # x1 - x0 is the width of the button
            # stare_fill is a number between 0.0 and 1.0 that shows how close you are to clicking the
            # button by staring at it
            # i did a min(1.0, stare_fill) because sometimes stare_fill might be bigger than 1.0 because of timing.
            # so min just picks the smaller of the two numbers, it makes sure the value never goes over 1.0
            # use max(0.0,...) to make sure the value never goes below 0.0
            # after both max and min, the value is guaranteed to be between 0.0 and 1.0
            # We multiply to find what percent of the bar’s total width should be colored in
            bar_width = int((x1 - x0) * max(0.0, min(1.0, stare_fill)))
            # cv2.rectangle draws a rectangle on the picture frame
            # x0 is how far across the screen you start
            # y1 - 10 is how far down the screen you start
            # OpenCV's cv2.rectangle needs five different peices of information to draw a rectangle
            # 1. The picture frame to draw on
            # 2. The (x,y) coordinates of the top-left corner of the rectangle
            # 3. The (x,y) coordinates of the bottom-right corner of the rectangle
            # 4. The color of the rectangle in (B,G,R) format
            # 5. The thickness of the rectangle's border line,
            # First rectangle is the progress bar
            cv2.rectangle(
                picture_frame,
                (x0, y1 - 10),
                (x0 + bar_width, y1 - 5),
                (0, 215, 255),
                -1,
            )

        # Second rectangle is the button border
        cv2.rectangle(picture_frame, (x0 + 10, y0), (x1 - 10, y1), color, thick)

        # Use OpenCV’s putText function to render a text string onto the image frame
        cv2.putText(
            picture_frame,
            label,
            (x0 + 30, y0 + 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            color,
            2,
            cv2.LINE_AA,
        )


# Main loop
# keep looping until break
while True:
    # success is a boolean that is True if the frame was read correctly
    success, picture_frame = cap.read()
    if not success:
        break

    # cvtColor is an OpenCV function, it converts the picture frame from color to grayscale
    # OpenCV has a constant named COLOR_BGR2GRAY
    # The toolbox is cv2
    gray = cv2.cvtColor(picture_frame, cv2.COLOR_BGR2GRAY)
    # [:2] slicing, take the first two numbers and ignore the colors
    # picture_frame.shape is a list of three numbers height, width, color_channels
    height, width = picture_frame.shape[:2]

    # detect eyes each frame
    # eye_cascade is the eye-finding tool we loaded from the haarcascade_eye.xml file knows
    # what the eyes look like
    # detectMultiScale() is a built-in function from OpenCV's CascadeClassifier class
    # It looks for objects (eyes) of different sizes in the input image (gray)
    # takes the webcam image that is in black-and-white, the scaleFactor aka how much smaller
    # the search window gets each time it looks for eyes and minNeighbors aka how many times the
    # detector has to see the same eye in almost the same spot before it considers it really being there
    found_eye_boxes = eye_cascade.detectMultiScale(
        gray, scaleFactor=SCALE_FACTOR, minNeighbors=MIN_NEIGHBORS
    )

    # update blink counter
    # len() is a built-in Python function that counts how many items are in a list
    if len(found_eye_boxes) == 0:
        # if it doesn't see any eyes, add 1 to a running counter
        blink_frame_count += 1
    else:
        # if it does see eyes, set the counter back to 0
        blink_frame_count = 0

    # draw vertical thirds
    # take the whole width of the picture frame and divide it into three
    third = width // 3
    # We want two vertical divider lines (one at one-third and one at two-thirds)
    for i in (third, 2 * third):
        # line draws a line on the picture frame
        # 1. The picture frame to draw on
        # 2. (i, 0) is the starting dot of the line, 0 is at the very top
        # 3. (i, height) is the ending dot of the line, height is at the very bottom
        # 4. the line's color, BGR values (0-255),
        # 5. the line's thickness in pixels
        # 6. Line Anti-Aliased, draws the line with blended edges so it looks smooth
        cv2.line(picture_frame, (i, 0), (i, height), (60, 60, 60), 1, cv2.LINE_AA)

    # collect eye centers and draw boxes
    # eye_centers starts with an empty list
    eye_centers = []
    # x is how far you have to move right from the left edge of the picture frame
    # y is how far you have to move down from the top edge of the picture frame
    for x, y, eye_box_width, eye_box_height in found_eye_boxes:
        # calculate the center of each eye box, go half the width to the right, go half the height down
        center_x, center_y = x + eye_box_width // 2, y + eye_box_height // 2
        # Take the center coordinate point and add it to the end of the eye_centers list
        eye_centers.append((center_x, center_y))
        # draw the eye box in green, 255 means full green light intensity
        cv2.rectangle(
            picture_frame,
            (x, y),
            (x + eye_box_width, y + eye_box_height),
            (0, 255, 0),
            2,
        )
        # draw the center of the eye in red, 255 means full red light intensity
        cv2.circle(picture_frame, (center_x, center_y), 4, (0, 0, 255), -1)

    # if eye_centers is not empty the code inside the if statement runs
    if eye_centers:
        # take the x-values of each (x,y) coordinate pair in the eye_centers list
        # add together all the x-coordinates of the eye centers and divide by the number of eye centers in the list
        average_center_x = sum(c[0] for c in eye_centers) / len(eye_centers)

        smoothed_horizontal_eye_position = (
            average_center_x
            # None means nothing here yet
            # checks if it saved the old eye-position vale
            if avg_horizontal_position_of_eyes is None
            # Smoothing step, take a slice of the new position
            else SMOOTH_ALPHA * average_center_x
            # take a slice of the old position
            + (1 - SMOOTH_ALPHA) * avg_horizontal_position_of_eyes
        )
        avg_horizontal_position_of_eyes = smoothed_horizontal_eye_position

        # Make a new variable named current_region
        # pick_region_with_margin() function looks at the total width of the camera frame and
        # cuts it into three sections (left, center, right) and adds a margin zone

        current_region = pick_region_with_margin(
            # give it the x-position of the dot, the width of the picture frame
            # take the value currently in current_menu_section and pass it in as prev_region
            smoothed_horizontal_eye_position,
            width,
            prev_region=current_menu_section,
        )

        # time.time() is a built-in Python function that fetches the current time in seconds
        current_time = time.time()
        # check to see if the eyes have move to a different menu section
        if current_menu_section != current_region:
            # update the current menu section to the new region
            current_menu_section = current_region
            # mark the time when the eyes first started looking at the new menu section
            section_start_time = current_time
            print("Current section:", current_region)
        # Subtract the time the instant the eyes first started looking from the current time
        if section_start_time:
            stare_time = current_time - section_start_time
        else:
            stare_time = 0.0

        # current_menu_section is the variable that stores which part of the screen the eyes
        # are looking at right now, it can be left, center, right, or if it did not find any eyes yet None
        # if current_menu_section is NOT empty aka we know shich section the eyes are looking at
        if current_menu_section is not None:
            draw_menu(
                picture_frame,
                section_to_index(current_menu_section),
                stare_time / STARE_SECONDS,
            )
        else:
            draw_menu(picture_frame, active_menu_index=-1, stare_fill=0.0)

        # Stare to select because ig you keep your eyes pointed ar one menu button
        # for a certain amont of time it counts as a click
        if current_menu_section is not None and stare_time >= STARE_SECONDS:
            chosen = MENU_ITEMS[section_to_index(current_menu_section)]
            cv2.putText(
                picture_frame,
                f"Selected: {chosen}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 255, 0),
                3,
                cv2.LINE_AA,
            )
            section_start_time = current_time  # allow repeated selections
    else:
        # no centers found this frame
        draw_menu(picture_frame, active_menu_index=-1, stare_fill=0.0)
        current_menu_section = None
        section_start_time = None
        avg_x = None

    # show smoothed gaze marker
    if smoothed_horizontal_eye_position is not None:
        cv2.circle(
            picture_frame,
            (int(smoothed_horizontal_eye_position), height // 2),
            6,
            (255, 255, 0),
            -1,
        )

    # blink-to-click (after section is known)
    if current_menu_section is not None and blink_frame_count >= BLINK_FRAMES:
        chosen = MENU_ITEMS[section_to_index(current_menu_section)]
        cv2.putText(
            picture_frame,
            f"Selected: {chosen}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 255, 0),
            3,
            cv2.LINE_AA,
        )
        # print to console to demonstrate the detected selection
        print("Selected:", chosen)
        blink_frame_count = 0
        section_start_time = None  # reset dwell

    cv2.imshow("Gaze Menu PoC", picture_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# close the webcam
cap.release()
# close any windows that OpenCV opened
cv2.destroyAllWindows()
