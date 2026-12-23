"""Web-only shooter association. Never modifies the original pose landmarks.

Coordinates here are normalized image coordinates. Clothing color is a cheap
continuity cue, not face recognition or an identity guarantee. Ambiguous
frames are intentionally rejected instead of sent to the shot detector.
"""
from dataclasses import dataclass
import math
import numpy as np


def _point(points, i, confidence=.30):
    p = points[i]
    visibility = getattr(p, "visibility", None)
    if visibility is not None and (not math.isfinite(visibility) or visibility < confidence):
        return None
    x, y = float(p.x), float(p.y)
    if not (math.isfinite(x) and math.isfinite(y) and -.08 <= x <= 1.08 and -.08 <= y <= 1.08):
        return None
    return np.array((x, y), dtype=float)


def _color_signature(frame, center, scale):
    """Histogram of a small chest patch; no face or biometric identifiers."""
    h, w = frame.shape[:2]
    cx, cy = center * (w, h)
    radius = max(4, min(35, int(.14 * scale * min(w, h))))
    patch = frame[max(0, int(cy)-radius):min(h, int(cy)+radius+1),
                  max(0, int(cx)-radius):min(w, int(cx)+radius+1)]
    if patch.size < 48:
        return None
    values = patch.reshape(-1, 3).astype(float)
    # Normalize brightness: colored jerseys remain similar under mild lighting changes.
    total = values.sum(axis=1)
    colors = values / np.maximum(total[:, None], 1)
    bins = np.clip((colors * 5).astype(int), 0, 4)
    index = bins[:, 0] * 25 + bins[:, 1] * 5 + bins[:, 2]
    # Separate very dark pixels from gray/white rather than treating them as jersey color.
    index[total < 54] = 125
    hist = np.bincount(index, minlength=126).astype(float)
    return hist / hist.sum()


@dataclass
class Candidate:
    points: object
    center: np.ndarray
    scale: float
    appearance: object


def _candidate(points, frame):
    if len(points) < 33:
        return None
    left, right = _point(points, 11), _point(points, 12)
    # The shoulder midpoint is stable through the arm motion and is independent
    # of whether the feet are in frame. Require both shoulder estimates.
    if left is None or right is None:
        return None
    shoulders = (left + right) / 2
    if not (0 <= shoulders[0] <= 1 and 0 <= shoulders[1] <= 1):
        return None
    hip_l, hip_r = _point(points, 23), _point(points, 24)
    nose = _point(points, 0)
    span = float(np.linalg.norm(left-right))
    scale = max(.09, span, 2 * float(np.linalg.norm(nose-shoulders)) if nose is not None else 0)
    if hip_l is not None and hip_r is not None:
        torso = (hip_l + hip_r) / 2 - shoulders
        scale = max(scale, float(np.linalg.norm(torso)))
        chest = shoulders + .23 * torso
    else:
        chest = shoulders + np.array((0., .20 * scale))
    chest = np.clip(chest, 0., 1.)
    return Candidate(points, chest, scale, _color_signature(frame, chest, scale))


def _distance(a, b):
    return float(np.linalg.norm(a-b))


def _appearance_distance(a, b):
    if a is None or b is None:
        return None
    return 1. - float(np.minimum(a, b).sum())


class ShooterLock:
    """Associate multi-pose results to a user-marked chest in the opening frame."""
    def __init__(self, seed=(.5, .4)):
        self.seed = np.asarray(seed, dtype=float)
        self.last = None
        self.reference = None
        self.velocity = np.zeros(2)
        self.last_time = None
        self.expired = False
        self.status = "Waiting for shooter"

    def select(self, poses, frame, time_s):
        if self.expired:
            return None
        if self.last_time is not None and time_s - self.last_time > .90:
            # Avoid re-locking onto a different player after a prolonged occlusion.
            self.expired = True
            self.status = "Shooter lost - retry with a clearer clip"
            return None
        if self.last is None and time_s > 1.0:
            self.expired = True
            self.status = "Shooter not found - adjust starting marker"
            return None
        candidates = [c for p in poses if (c := _candidate(p, frame)) is not None]
        ranked = []
        if self.last is None:
            for c in candidates:
                d = _distance(c.center, self.seed)
                if d <= .18:
                    ranked.append((d, c))
            ambiguity = .035
        else:
            dt = max(.001, time_s - self.last_time)
            predicted = self.last.center + self.velocity * min(dt, .20)
            gate = min(.24, max(.07, .45 * self.last.scale) + .16 * min(dt, .6))
            for c in candidates:
                d = _distance(c.center, predicted)
                scale_change = abs(math.log(c.scale / self.last.scale))
                appearance = _appearance_distance(c.appearance, self.reference)
                if d > gate or scale_change > .90:
                    continue
                # A large color change is a strong reason not to switch bodies.
                # It may also be an occluded shirt, which is deliberately skipped.
                if appearance is not None and appearance > .64:
                    continue
                score = d / gate + .25 * scale_change + .85 * (appearance if appearance is not None else .30)
                ranked.append((score, c))
            ambiguity = .13
        ranked.sort(key=lambda item: item[0])
        if not ranked or (len(ranked) > 1 and ranked[1][0]-ranked[0][0] < ambiguity):
            self.status = "Shooter uncertain - skipping frame"
            return None
        chosen = ranked[0][1]
        if self.last is not None:
            dt = max(.001, time_s - self.last_time)
            velocity = (chosen.center - self.last.center) / dt
            speed = float(np.linalg.norm(velocity))
            if speed > .8:
                velocity *= .8 / speed
            self.velocity = .55 * self.velocity + .45 * velocity
        if self.reference is None:
            self.reference = chosen.appearance
        elif chosen.appearance is not None:
            # Adapt very slowly, and only to a close match, to avoid identity drift.
            if _appearance_distance(chosen.appearance, self.reference) < .30:
                self.reference = .97 * self.reference + .03 * chosen.appearance
        self.last, self.last_time = chosen, time_s
        self.status = "Shooter locked"
        return chosen.points


def create_multi_pose(model_path):
    """Same MediaPipe model as JumpShot AI; only change detection mode/count."""
    import mediapipe as mp
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=3,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def detect_multi(pose, frame, timestamp_ms):
    import cv2
    import mediapipe as mp
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return pose.detect_for_video(image, timestamp_ms).pose_landmarks
