# pose/landmarker.py
import urllib.request
import mediapipe as mp
from mediapipe.tasks.python import vision
from config import (MODEL_URL, MODEL_PATH, DETECTION_CONFIDENCE,
                    PRESENCE_CONFIDENCE, TRACKING_CONFIDENCE)

def download_model():
    """Download the MediaPipe model file if not already present."""
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

def create_landmarker():
    """Set up and return a configured PoseLandmarker instance."""
    base_options = mp.tasks.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        num_poses=1,
        min_pose_detection_confidence=DETECTION_CONFIDENCE,
        min_pose_presence_confidence=PRESENCE_CONFIDENCE,
        min_tracking_confidence=TRACKING_CONFIDENCE
    )
    return vision.PoseLandmarker.create_from_options(options)

def detect(landmarker, frame):
    """
    Run pose detection on a BGR OpenCV frame.
    Returns the MediaPipe result object.
    """
    import cv2
    import mediapipe as mp
    rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return landmarker.detect(mp_image)

def run_on_video(video_path, callback):
    """
    Runs pose detection on every frame of a video file.
    Calls callback(frame, result, w, h) for each frame.
    Pass any .mp4 file path instead of webcam index.
    """
    import cv2
    cap = cv2.VideoCapture(video_path) 

    landmarker = create_landmarker()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        result  = detect(landmarker, frame)
        callback(frame, result, w, h)

    cap.release()