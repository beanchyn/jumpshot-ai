# pose/angles.py math stuff
import numpy as np

def calculate_angle(a, b, c):
    """
    Calculate the angle at point b formed by points a-b-c.
    Returns angle in degrees (0-180).
    """
    a = np.array(a)  # first point
    b = np.array(b)  # vertex — angle is measured here
    c = np.array(c)  # end point

    ba = a - b
    bc = c - b

    # angle using dot product formula
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    cosine = np.clip(cosine, -1.0, 1.0)  # guard against floating point errors
    return round(np.degrees(np.arccos(cosine)), 1)

def get_point(landmarks, index, w, h):
    """Convert a normalized MediaPipe landmark to pixel coordinates."""
    lm = landmarks[index]
    return [lm.x * w, lm.y * h]

def analyze_frame(landmarks, w, h):
    """Extract angles from current frame — skips any joints not visible."""

    def visible(index, threshold=0.5):
        return landmarks[index].visibility > threshold

    result = {}

    # elbow angle — only if full arm visible
    if visible(12) and visible(14) and visible(16):
        shoulder = get_point(landmarks, 12, w, h)
        elbow    = get_point(landmarks, 14, w, h)
        wrist    = get_point(landmarks, 16, w, h)
        result["elbow_angle"] = calculate_angle(shoulder, elbow, wrist)
        result["elbow_pos"]   = elbow

    # knee angle — only if full leg visible
    if visible(24) and visible(26) and visible(28):
        hip   = get_point(landmarks, 24, w, h)
        knee  = get_point(landmarks, 26, w, h)
        ankle = get_point(landmarks, 28, w, h)
        result["knee_angle"] = calculate_angle(hip, knee, ankle)
        result["knee_pos"]   = knee

    # foot stagger — only if both feet visible
    if visible(31) and visible(32):
        result["foot_stagger"] = abs(landmarks[32].x - landmarks[31].x)

    return result   