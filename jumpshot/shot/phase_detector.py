# shot/phase_detector.py
from collections import deque
from pose.angles import calculate_angle
from config import (
    BUFFER_SIZE, CONFIRM_FRAMES,
    HIP_DROP_VEL, HIP_RISE_VEL, ELBOW_RISE_VEL, WRIST_RISE_VEL, WRIST_DROP_VEL,
    SETUP_KNEE_MIN, SETUP_KNEE_MAX, DIP_KNEE_THRESHOLD,
    DRIVE_ELBOW_MIN, DRIVE_ELBOW_MAX, RELEASE_ARM_EXT,
    FEET_WIDTH_MIN, FOOT_STAGGER_MIN, WRIST_ABOVE_SHOULDER
)

class ShotPhaseDetector:

    PHASES = ["idle", "setup", "dip", "drive", "release", "follow_through"]

    def __init__(self, buffer_size=BUFFER_SIZE, confirm_frames=CONFIRM_FRAMES):
        self.current_phase     = "idle"
        self.buffer_size       = buffer_size
        self.phase_frame_count = 0
        # rolling history buffers so we can calculate velocity (movement over time)
        self.hip_y_history      = deque(maxlen=buffer_size)
        self.wrist_y_history    = deque(maxlen=buffer_size)
        self.elbow_y_history    = deque(maxlen=buffer_size)
        self.knee_angle_history = deque(maxlen=buffer_size)
        # confirmation window — candidate phase must hold for N frames before committing
        self.confirm_frames  = confirm_frames
        self.candidate_phase = None
        self.candidate_count = 0

    def update(self, landmarks, w, h):
        """Call every frame with current landmarks. Returns the current phase string."""
        shoot_shoulder = landmarks[12]
        shoot_elbow    = landmarks[14]
        shoot_wrist    = landmarks[16]
        shoot_hip      = landmarks[24]
        shoot_knee     = landmarks[26]
        shoot_ankle    = landmarks[28]
        shoot_foot     = landmarks[32]  # right foot index toe
        guide_foot     = landmarks[31]  # left foot index toe

        # push latest positions into history buffers
        self.hip_y_history.append(shoot_hip.y)
        self.wrist_y_history.append(shoot_wrist.y)
        self.elbow_y_history.append(shoot_elbow.y)

        knee_angle = calculate_angle(
            [shoot_hip.x,  shoot_hip.y],
            [shoot_knee.x, shoot_knee.y],
            [shoot_ankle.x, shoot_ankle.y]
        )
        self.knee_angle_history.append(knee_angle)

        # need a full buffer before velocity is meaningful
        if len(self.hip_y_history) < self.buffer_size:
            return self.current_phase

        # velocity = change over the buffer window
        # positive = moving DOWN (Y increases downward in image coordinates)
        hip_vel   = self.hip_y_history[-1]   - self.hip_y_history[0]
        wrist_vel = self.wrist_y_history[-1]  - self.wrist_y_history[0]
        elbow_vel = self.elbow_y_history[-1]  - self.elbow_y_history[0]

        avg_knee_angle = sum(self.knee_angle_history) / len(self.knee_angle_history)

        elbow_angle = calculate_angle(
            [shoot_shoulder.x, shoot_shoulder.y],
            [shoot_elbow.x,    shoot_elbow.y],
            [shoot_wrist.x,    shoot_wrist.y]
        )

        foot_stagger = abs(shoot_foot.x  - guide_foot.x)
        foot_width   = abs(shoot_ankle.x - landmarks[27].x)

        new_phase = self._detect_phase(
            shoot_wrist, shoot_shoulder,
            hip_vel, wrist_vel, elbow_vel,
            avg_knee_angle, elbow_angle,
            foot_stagger, foot_width
        )

        if new_phase != self.current_phase:
            print(f"Phase: {self.current_phase} -> {new_phase}")
            self.current_phase = new_phase
            self.phase_frame_count = 0
        else:
            self.phase_frame_count += 1

        return self.current_phase

    def _confirm(self, candidate):
        """Require a candidate phase to hold for confirm_frames before committing."""
        if candidate == self.current_phase:
            self.candidate_phase = None
            self.candidate_count = 0
            return self.current_phase

        if candidate == self.candidate_phase:
            self.candidate_count += 1
        else:
            self.candidate_phase = candidate
            self.candidate_count = 1

        if self.candidate_count >= self.confirm_frames:
            self.candidate_phase = None
            self.candidate_count = 0
            return candidate

        return self.current_phase

    def _detect_phase(self, wrist, shoulder,
                      hip_vel, wrist_vel, elbow_vel,
                      knee_angle, elbow_angle,
                      foot_stagger, foot_width):

        # FOLLOW-THROUGH → IDLE
        if self.current_phase == "follow_through":
            if self.phase_frame_count > 20:
                return "idle"
            return "follow_through"

        # RELEASE → FOLLOW-THROUGH: wrist starts descending after peak
        if self.current_phase == "release":
            if wrist_vel > WRIST_DROP_VEL or self.phase_frame_count > 30:
                return self._confirm("follow_through")
            return "release"

        if self.current_phase == "drive":
            arm_extended = elbow_angle > 140        # slightly looser
            wrist_high   = wrist.y < shoulder.y - 0.02  # slightly looser
            wrist_rising = wrist_vel < -0.004       # slightly looser
        # 2 out of 3 is enough
            conditions = [arm_extended, wrist_high, wrist_rising]
            if sum(conditions) >= 2:
                return self._confirm("release")

        # DIP → DRIVE: elbow at ~90° pocket, hips reversing upward, elbow rising
        if self.current_phase == "dip":
            elbow_at_pocket = DRIVE_ELBOW_MIN < elbow_angle < DRIVE_ELBOW_MAX
            hips_reversing  = hip_vel < HIP_RISE_VEL
            elbow_rising    = elbow_vel < ELBOW_RISE_VEL
            if elbow_at_pocket and hips_reversing and elbow_rising:
                return self._confirm("drive")

        # SETUP → DIP: hips drop, knees bending into quarter-squat
        if self.current_phase == "setup":
            loading_squat = knee_angle < DIP_KNEE_THRESHOLD
            hips_dropping = hip_vel > HIP_DROP_VEL
            if loading_squat and hips_dropping:
                return self._confirm("dip")

        # IDLE → SETUP: standing ready, feet wide and staggered
        if self.current_phase == "idle":
            knees_ready    = SETUP_KNEE_MIN < knee_angle < SETUP_KNEE_MAX
            feet_wide      = foot_width   > FEET_WIDTH_MIN
            feet_staggered = foot_stagger > FOOT_STAGGER_MIN
            if knees_ready and feet_wide and feet_staggered:
                return self._confirm("setup")

        return self.current_phase