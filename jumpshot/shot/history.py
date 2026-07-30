# shot/history.py
import json
import os
from datetime import datetime

HISTORY_PATH = "shot_history.json"

def load_history():
    """Load existing session history from disk."""
    if not os.path.exists(HISTORY_PATH):
        return []
    with open(HISTORY_PATH, "r") as f:
        return json.load(f)

def save_session(phase_data, llm_feedback):
    """
    Save a completed session to history.
    phase_data = angles collected per phase this session
    llm_feedback = the coaching text from Claude
    """
    history = load_history()

    session = {
        "timestamp":    datetime.now().strftime("%Y-%m-%d %H:%M"),
        "phase_data":   phase_data,
        "llm_feedback": llm_feedback,
    }
    history.append(session)

    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)

    print(f"Session saved -> {HISTORY_PATH}")
    return session

def get_improvement_summary():
    """
    Compare the last two sessions and return a summary of what changed.
    Returns None if fewer than 2 sessions exist.
    """
    history = load_history()
    if len(history) < 2:
        return None

    latest = history[-1]
    previous = history[-2]

    lines = []
    lines.append(f"Last session: {previous['timestamp']}")
    lines.append(f"This session: {latest['timestamp']}")
    lines.append("")

    # compare angles across phases
    for phase in ["setup", "dip", "drive", "release"]:
        latest_angles   = latest["phase_data"].get(phase, {})
        previous_angles = previous["phase_data"].get(phase, {})

        for metric in ["elbow_angle", "knee_angle"]:
            if metric in latest_angles and metric in previous_angles:
                diff  = round(latest_angles[metric] - previous_angles[metric], 1)
                arrow = "up" if diff > 0 else "down"
                label = metric.replace("_", " ")
                lines.append(
                    f"{phase.upper()} {label}: "
                    f"{previous_angles[metric]}° -> {latest_angles[metric]}° "
                    f"({arrow} {abs(diff)}°)"
                )

    return "\n".join(lines)