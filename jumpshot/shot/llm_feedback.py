# shot/llm_feedback.py
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

def build_prompt(phase_data):
    lines = []
    for phase, angles in phase_data.items():
        angle_strs = ", ".join(
            f"{k.replace('_', ' ')}: {v}°" if 'angle' in k
            else f"{k.replace('_', ' ')}: {v:.3f}"
            for k, v in angles.items()
        )
        lines.append(f"- {phase.upper()}: {angle_strs}")

    angle_summary = "\n".join(lines)

    return f"""You are a professional basketball shooting coach analyzing a player's jump shot form.

Here is the biomechanical data measured from their shot:

{angle_summary}

Pro benchmarks for reference:
- Setup: knee angle 118-170°, foot stagger 0.01-0.15
- Dip: knee angle 98-162° (ideal 110-125°)
- Drive: elbow angle 79-111° (ideal ~90° L-shape)
- Release: elbow angle should reach 150°+ (full extension)
- Follow-through: elbow 90-172°

Give 2-3 sentences of specific, actionable coaching feedback in a warm but direct tone.
Focus on the most important thing to fix first.
Reference specific angles in your feedback.
Do not use bullet points — write it as a coach talking to a player.
Keep it under 60 words."""


def get_llm_feedback(phase_data):
    """Send phase angle data to Gemini and get coaching feedback back."""
    if not phase_data:
        return None

    try:
        prompt   = build_prompt(phase_data)
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )
        return response.text.strip()

    except Exception as e:
        print(f"LLM feedback error: {e}")
        return None