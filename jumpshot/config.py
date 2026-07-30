# config.py
# all thresholds and constants 

# mediapipe model
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
MODEL_PATH = "pose_landmarker_heavy.task"

# mediapipe confidence thresholds
DETECTION_CONFIDENCE  = 0.5
PRESENCE_CONFIDENCE   = 0.5
TRACKING_CONFIDENCE   = 0.5

# phase detector tuning
BUFFER_SIZE    = 8   # frames of history used to calculate velocity
CONFIRM_FRAMES = 4   # frames a signal must hold before phase commits

# velocity thresholds (normalized coords — positive = moving down in image)
HIP_DROP_VEL    =  0.006   # hips moving down → dip starting
HIP_RISE_VEL    = -0.006   # hips moving up   → drive starting
ELBOW_RISE_VEL  = -0.004   # elbow rising      → upper body engaging
WRIST_RISE_VEL  = -0.006   # wrist snapping up → release
WRIST_DROP_VEL  =  0.004   # wrist coming down → follow-through

# angle thresholds (degrees)
SETUP_KNEE_MIN      = 130
SETUP_KNEE_MAX      = 170
DIP_KNEE_THRESHOLD  = 140   # below this = in dip
DIP_KNEE_IDEAL_MIN  = 110   # research: quarter-squat sweet spot
DIP_KNEE_IDEAL_MAX  = 125
DRIVE_ELBOW_MIN     = 75    # ~90° L-shape at shooting pocket
DRIVE_ELBOW_MAX     = 110
RELEASE_ARM_EXT     = 150   # arm nearly straight at release

# spatial thresholds (normalized 0-1)
FEET_WIDTH_MIN      = 0.05  # minimum ankle separation
FOOT_STAGGER_MIN    = 0.01  # shooting foot ahead of guide foot
WRIST_ABOVE_SHOULDER = 0.04 # wrist must be this far above shoulder at release

# display
PHASE_COLORS = {
    "idle":           (128, 128, 128),
    "setup":          (255, 200, 0),
    "dip":            (147, 112, 219),
    "drive":          (0,   200, 150),
    "release":        (255, 100, 50),
    "follow_through": (50,  200, 255),
}