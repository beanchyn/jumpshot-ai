"""Synthetic evidence tests for the recorded-video phase policy.

The fake base reproduces the original detector's small _confirm interface.
No MediaPipe model or real-world accuracy claims are implied.
"""
from collections import deque
from types import SimpleNamespace
import unittest

from video_phase_timing import video_detector_type

CONFIG = SimpleNamespace(
    BUFFER_SIZE=8,
    HIP_RISE_VEL=-.006, HIP_DROP_VEL=.006, ELBOW_RISE_VEL=-.004,
    WRIST_RISE_VEL=-.006, WRIST_DROP_VEL=.004,
    SETUP_KNEE_MIN=130, SETUP_KNEE_MAX=170, DIP_KNEE_THRESHOLD=140,
    DRIVE_ELBOW_MIN=75, DRIVE_ELBOW_MAX=110,
    FEET_WIDTH_MIN=.05, FOOT_STAGGER_MIN=.01,
)


class OriginalInterface:
    def __init__(self, buffer_size=8, confirm_frames=4):
        self.current_phase = "idle"
        self.buffer_size = buffer_size
        self.confirm_frames = confirm_frames
        self.phase_frame_count = 0
        self.candidate_phase = None
        self.candidate_count = 0
        self.knee_angle_history = deque(maxlen=buffer_size)

    def update(self, *args):
        raise NotImplementedError("The real original update remains inherited.")

    def _confirm(self, candidate):
        if candidate == self.current_phase:
            self.candidate_phase, self.candidate_count = None, 0
            return self.current_phase
        if candidate == self.candidate_phase:
            self.candidate_count += 1
        else:
            self.candidate_phase, self.candidate_count = candidate, 1
        if self.candidate_count >= self.confirm_frames:
            self.candidate_phase, self.candidate_count = None, 0
            return candidate
        return self.current_phase


VideoDetector = video_detector_type(OriginalInterface, CONFIG)


def frame(detector, **overrides):
    defaults = dict(wrist=SimpleNamespace(y=.50), shoulder=SimpleNamespace(y=.40),
                    hip_vel=0., wrist_vel=0., elbow_vel=0., knee_angle=155.,
                    elbow_angle=120., foot_stagger=.05, foot_width=.09)
    defaults.update(overrides)
    detector.knee_angle_history.append(defaults["knee_angle"])
    phase = detector._detect_phase(**defaults)
    if phase != detector.current_phase:
        detector.current_phase, detector.phase_frame_count = phase, 0
    else:
        detector.phase_frame_count += 1
    return phase


def repeat(detector, count=None, **evidence):
    for _ in range(count if count is not None else detector.confirm_frames):
        frame(detector, **evidence)
    return detector.current_phase


class VideoTimingTests(unittest.TestCase):
    def test_original_update_inherited(self):
        self.assertIs(VideoDetector.update, OriginalInterface.update)
        self.assertNotIn("update", VideoDetector.__dict__)

    def test_fast_shot_all_five_phases(self):
        for fps in (30, 60):
            with self.subTest(fps=fps):
                d=VideoDetector(fps)
                self.assertEqual(repeat(d), "setup")
                self.assertEqual(repeat(d, knee_angle=128, hip_vel=.02), "dip")
                self.assertEqual(repeat(d, knee_angle=145, elbow_angle=127,
                                       elbow_vel=-.03, wrist_vel=-.03, hip_vel=-.02), "drive")
                self.assertEqual(repeat(d, wrist=SimpleNamespace(y=.28), elbow_angle=157,
                                       wrist_vel=-.03), "release")
                self.assertEqual(repeat(d, count=round(.25*fps), wrist=SimpleNamespace(y=.25),
                                       elbow_angle=160, wrist_vel=0.), "follow_through")

    def test_static_pose_does_not_invent_drive(self):
        d=VideoDetector()
        d.current_phase="dip"
        self.assertEqual(repeat(d, count=90, elbow_angle=90, knee_angle=128), "dip")

    def test_nonconsecutive_motion_does_not_accumulate(self):
        d=VideoDetector()
        d.current_phase="dip"
        drive=dict(elbow_vel=-.03, hip_vel=-.03, wrist_vel=-.03)
        self.assertEqual(frame(d, **drive), "dip")
        self.assertEqual(frame(d), "dip")
        self.assertEqual(frame(d, **drive), "dip")
        self.assertEqual(frame(d, **drive), "drive")

    def test_follow_through_requires_release_and_evidence(self):
        d=VideoDetector()
        d.current_phase="release"
        # Long static, low, bent arm cannot fabricate a follow-through.
        self.assertEqual(repeat(d, count=90, elbow_angle=90), "release")
        self.assertEqual(repeat(d, wrist=SimpleNamespace(y=.26), elbow_angle=160),
                         "follow_through")

    def test_windows_scale_with_video_fps(self):
        self.assertEqual((VideoDetector(30).buffer_size, VideoDetector(30).confirm_frames), (5, 2))
        self.assertEqual((VideoDetector(60).buffer_size, VideoDetector(60).confirm_frames), (10, 4))

    def test_still_standing_does_not_invent_dip(self):
        d=VideoDetector()
        self.assertEqual(repeat(d, count=100, knee_angle=155), "setup")

if __name__ == "__main__":
    unittest.main()
