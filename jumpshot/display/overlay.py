# display/overlay.py
import cv2
from config import PHASE_COLORS

def draw_landmarks(frame, pose_landmarks, w, h):
    """Draw joint dots and skeleton lines on the frame."""
    for lm in pose_landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

    connections = [
        (11, 12),           # shoulders
        (11, 13), (13, 15), # left arm
        (12, 14), (14, 16), # right arm
        (11, 23), (12, 24), # torso sides
        (23, 24),           # hips
        (23, 25), (25, 27), # left leg
        (24, 26), (26, 28), # right leg
    ]
    for start, end in connections:
        x1, y1 = int(pose_landmarks[start].x * w), int(pose_landmarks[start].y * h)
        x2, y2 = int(pose_landmarks[end].x   * w), int(pose_landmarks[end].y   * h)
        cv2.line(frame, (x1, y1), (x2, y2), (0, 180, 255), 2)

def draw_angle_label(frame, angle, position):
    """Draw an angle value next to a joint on the frame."""
    x, y = int(position[0]), int(position[1])
    cv2.putText(frame, f"{angle}°", (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

def draw_phase_banner(frame, phase):
    """Draw the current phase label in the top-left corner."""
    color = PHASE_COLORS[phase]
    cv2.rectangle(frame, (0, 0), (260, 45), (0, 0, 0), -1)
    cv2.putText(frame, f"Phase: {phase.upper()}", (10, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)

def draw_feedback(frame, feedback):
    """Draw feedback messages below the phase banner."""
    for i, (text, color) in enumerate(feedback):
        cv2.putText(frame, text, (10, 85 + i * 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        
def collect_feedback_summary(feedback_log):
    """
    feedback_log = list of (phase, message) tuples collected across all frames.
    Returns the most common issue per phase.
    """
    from collections import Counter

    by_phase = {}
    for phase, message in feedback_log:
        by_phase.setdefault(phase, []).append(message)

    summary = {}
    for phase, messages in by_phase.items():
        # most common message = the most persistent issue in that phase
        most_common = Counter(messages).most_common(1)[0][0]
        summary[phase] = most_common

    return summary