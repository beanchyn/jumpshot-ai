# shot/feedback.py
import json
import os
from config import (DIP_KNEE_IDEAL_MIN, DIP_KNEE_IDEAL_MAX,
                    DRIVE_ELBOW_MIN, DRIVE_ELBOW_MAX, RELEASE_ARM_EXT)

# ─────────────────────────────────────────────────────────────
# load pro benchmark at startup
# if the file doesn't exist yet (haven't run pipeline),
# falls back to hardcoded values so the app still works
# ─────────────────────────────────────────────────────────────
_BENCHMARK_PATH = "pro_benchmark.json"
PRO_BENCHMARK   = {}

if os.path.exists(_BENCHMARK_PATH):
    with open(_BENCHMARK_PATH) as f:
        PRO_BENCHMARK = json.load(f)
    print("Loaded pro benchmark data ✓")
else:
    print("No benchmark file found — using hardcoded ranges")


def _get_range(phase, metric, fallback_min, fallback_max):
    """
    Try to pull ideal range from the pro benchmark.
    If the benchmark doesn't have data for this phase/metric yet,
    fall back to the hardcoded values from config.py.
    """
    try:
        stats = PRO_BENCHMARK[phase][metric]
        return stats["ideal_min"], stats["ideal_max"], stats["mean"]
    except KeyError:
        # no benchmark data yet — use hardcoded fallback
        mid = round((fallback_min + fallback_max) / 2, 1)
        return fallback_min, fallback_max, mid


def generate_feedback(angles, phase):
    """
    Returns a list of (message, BGR color) tuples for the current phase.
    Ranges come from pro benchmark data if available, hardcoded values otherwise.
    """
    feedback = []

    if phase == "setup":
        stagger = angles.get("foot_stagger", 0)
        # get ideal stagger range from benchmark, fallback to 0.01–0.15
        ideal_min, ideal_max, mean = _get_range("setup", "foot_stagger", 0.01, 0.15)
        if stagger < ideal_min:
            feedback.append((
                f"Stagger your shooting foot forward (yours: {stagger:.3f}, pros avg: {mean:.3f})",
                (0, 80, 255)
            ))
        else:
            feedback.append(("Good stance — foot staggered", (0, 200, 80)))

    elif phase == "dip":
        if "knee_angle" not in angles:
            feedback.append(("Lower body not visible — adjust camera", (128, 128, 128)))
            return feedback
        k = angles["knee_angle"]
        ideal_min, ideal_max, mean = _get_range("dip", "knee_angle",
                                                 DIP_KNEE_IDEAL_MIN, DIP_KNEE_IDEAL_MAX)
        if k > ideal_max:
            feedback.append((
                f"Bend deeper — {k}° (pros avg {mean}°, aim {ideal_min}–{ideal_max}°)",
                (0, 80, 255)
            ))
        elif k < ideal_min:
            feedback.append((
                f"Too deep — {k}° (pros avg {mean}°, aim {ideal_min}–{ideal_max}°)",
                (0, 165, 255)
            ))
        else:
            feedback.append((f"Good dip depth: {k}° (pro range)", (0, 200, 80)))

    elif phase == "drive":
        if "elbow_angle" not in angles:
            feedback.append(("Arm not visible — adjust camera", (128, 128, 128)))
            return feedback
        e = angles["elbow_angle"]
        ideal_min, ideal_max, mean = _get_range("drive", "elbow_angle",
                                                 DRIVE_ELBOW_MIN, DRIVE_ELBOW_MAX)
        if e < ideal_min:
            feedback.append((
                f"Elbow too tucked: {e}° (pros avg {mean}°, aim ~90°)",
                (0, 80, 255)
            ))
        elif e > ideal_max:
            feedback.append((
                f"Elbow too wide: {e}° (pros avg {mean}°, aim ~90°)",
                (0, 165, 255)
            ))
        else:
            feedback.append((f"Good elbow pocket: {e}° (pro range)", (0, 200, 80)))

    elif phase == "release":
        e = angles["elbow_angle"]
        ideal_min, ideal_max, mean = _get_range("release", "elbow_angle",
                                                 RELEASE_ARM_EXT, 180)
        if e < ideal_min:
            feedback.append((
                f"Extend fully — {e}° (pros avg {mean}°, aim {ideal_min}°+)",
                (0, 80, 255)
            ))
        else:
            feedback.append((f"Good arm extension: {e}° (pro range)", (0, 200, 80)))

    elif phase == "follow_through":
        feedback.append(("Hold your follow-through — reach into the cookie jar!", (255, 200, 0)))

    return feedback