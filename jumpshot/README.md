# 🏀 JumpShot AI

AI-powered basketball shooting form analyzer. Record live via webcam or 
upload a video and get phase-by-phase feedback on your jump shot mechanics 
compared to pro players.

## Tech Stack
- Python, MediaPipe, OpenCV, NumPy
- Google Gemini API (AI coaching feedback)
- Pro benchmark data built from Curry, KD, Dame, Klay, Booker, Kobe footage

## Setup

### 1. Clone the repo
git clone https://github.com/beanchyn/jumpshot-ai.git
cd jumpshot-ai

### 2. Install dependencies
pip install mediapipe opencv-python numpy google-genai python-dotenv

### 3. Add your Gemini API key
Create a .env file in the project root:
GEMINI_API_KEY=your-key-here
Get a free key at https://aistudio.google.com/app/apikey

### 4. Run
python main.py

Select mode:
  1 — Live webcam
  2 — Video file

## Building the Pro Benchmark (optional)
If you want to rebuild the benchmark from your own pro clips:
1. Add trimmed .mov/.mp4 clips to a folder named jumpshot_clips/
   Name them: playername_shot1.mov (e.g. curry_shot1.mov)
2. Update CLIPS_FOLDER in pro_data_pipeline.py to point to your folder
3. Run: python pro_data_pipeline.py

## Project Structure
jumpshot_ai/
├── main.py                  entry point
├── config.py                all thresholds and constants
├── pro_data_pipeline.py     offline script to build benchmark from pro clips
├── pro_benchmark.json       pre-built benchmark from pro footage
├── pose/
│   ├── landmarker.py        MediaPipe setup and detection
│   └── angles.py            joint angle math
├── shot/
│   ├── phase_detector.py    5-phase shot state machine
│   ├── feedback.py          rule-based feedback + benchmark comparison
│   ├── llm_feedback.py      Gemini AI coaching feedback
│   └── history.py           session save/load and improvement tracking
└── display/
    └── overlay.py           skeleton drawing and on-screen labels