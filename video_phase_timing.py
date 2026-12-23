"""Recorded-video phase recognition; all pose angle calculations stay original.

The base ShotPhaseDetector.update still calculates the same angles and
histories. This policy only changes when it commits a phase transition.
"""
import math


def video_detector_type(base, config):
    """Create a subclass using the user's original detector and configuration."""

    class VideoPhaseDetector(base):
        def __init__(self, fps=30):
            fps = fps if math.isfinite(fps) and 1 <= fps <= 120 else 30.0
            # The original window is eight frames at nominal 30 FPS.
            # Faster single-shot motion needs a shorter temporal window.
            super().__init__(buffer_size=max(2, round(5 * fps / 30)),
                             confirm_frames=max(1, round(2 * fps / 30)))
            self.fps = fps
            self.velocity_scale = (self.buffer_size - 1) * 30 / (
                max(1, config.BUFFER_SIZE - 1) * fps
            )

        def _detect_phase(self, wrist, shoulder, hip_vel, wrist_vel, elbow_vel,
                          knee_angle, elbow_angle, foot_stagger, foot_width):
            """Commit only on observable motion, not on an elapsed-time guess."""
            phase = self.current_phase
            scale = self.velocity_scale
            candidate = phase
            hip_up = hip_vel < config.HIP_RISE_VEL * scale
            hip_down = hip_vel > config.HIP_DROP_VEL * scale
            elbow_up = elbow_vel < config.ELBOW_RISE_VEL * scale
            wrist_up = wrist_vel < config.WRIST_RISE_VEL * scale
            wrist_down = wrist_vel > config.WRIST_DROP_VEL * scale
            wrist_high = wrist.y < shoulder.y - .02
            arm_extended = elbow_angle > 140
            elbow_pocket = config.DRIVE_ELBOW_MIN < elbow_angle < config.DRIVE_ELBOW_MAX
            knee_extension = (len(self.knee_angle_history) >= 2
                              and self.knee_angle_history[-1] - min(self.knee_angle_history) > 4)

            if phase == "idle":
                # Same stance criteria as the original detector.
                ready = config.SETUP_KNEE_MIN < knee_angle < config.SETUP_KNEE_MAX
                if ready and foot_width > config.FEET_WIDTH_MIN and foot_stagger > config.FOOT_STAGGER_MIN:
                    candidate = "setup"
            elif phase == "setup":
                if knee_angle < config.DIP_KNEE_THRESHOLD and hip_down:
                    candidate = "dip"
            elif phase == "dip":
                # Previous rule required the ideal pocket angle AND both hip
                # and elbow signals on the same frame. That missed quick
                # drives and made non-ideal form impossible to coach.
                lower_body_rising = hip_up or knee_extension
                upper_body_rising = elbow_up or wrist_up
                coordinated_lift = (elbow_up and wrist_up and not hip_down)
                if (upper_body_rising and lower_body_rising
                        or elbow_pocket and elbow_up and not hip_down
                        or coordinated_lift):
                    candidate = "drive"
            elif phase == "drive":
                # Original release criteria: two out of three signals, using
                # the scaled shorter-window wrist-rise threshold.
                if sum((arm_extended, wrist_high, wrist_up)) >= 2:
                    candidate = "release"
            elif phase == "release":
                # Follow-through can be held at the top, not just seen when
                # the arm is lowered. Require a visible extension/settling
                # signal, and briefly preserve the release phase.
                minimum = max(1, round(.067 * self.fps))
                held = wrist_high and arm_extended and wrist_vel >= config.WRIST_RISE_VEL * scale / 2
                if self.phase_frame_count >= minimum and (wrist_down or held):
                    candidate = "follow_through"
            elif phase == "follow_through":
                if self.phase_frame_count > round(20 * self.fps / 30) and not wrist_high:
                    candidate = "idle"

            # Calling _confirm even when there is no new candidate clears the
            # base class's pending count. Only consecutive evidence accumulates.
            return self._confirm(candidate)

    return VideoPhaseDetector
