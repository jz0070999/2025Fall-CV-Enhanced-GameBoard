import platform
import cv2

def get_video_capture_api():
    """Select the appropriate OpenCV API preference based on the operating system."""
    os_name = platform.system()
    if os_name == "Darwin":  # macOS
        # Use AVFoundation on macOS
        return cv2.CAP_AVFOUNDATION
    elif os_name == "Windows":
        # Use Microsoft Media Foundation (MSMF) or Direct Show (DSHOW) on Windows
        # MSMF is generally preferred on modern Windows systems
        # return cv2.CAP_DSHOW 
        return cv2.CAP_MSMF
    elif os_name == "Linux":
        # Use Video 4 Linux (V4L2) on Linux
        return cv2.CAP_V4L2
    else:
        # Fallback to CAP_ANY for other systems or if specific APIs fail
        print(f"Unknown OS: {os_name}. Using default backend (CAP_ANY).")
        return cv2.CAP_ANY