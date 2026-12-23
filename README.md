# JumpShot AI

**Computer vision–powered basketball shooting form analysis.**

JumpShot AI analyzes basketball shooting mechanics from video and provides phase-by-phase feedback using pose estimation, joint-angle measurements, benchmark comparisons, and optional generative AI coaching.

Built by [Brandon Chyn](https://github.com/beanchyn).

<!-- After deployment, add the verified Streamlit URL here:
**[Try the live demo](https://YOUR-ACTUAL-APP.streamlit.app/)**
-->

## Features

- **Pose estimation:** track body landmarks and visualize the shooting motion with a skeleton overlay.
- **Biomechanical measurements:** estimate elbow and knee angles and foot positioning from video.
- **Shot-phase detection:** identify setup, dip, drive, release, and follow-through using a state machine.
- **Benchmark feedback:** compare measured form with precomputed professional-player reference data and rule-based targets.
- **AI coaching:** generate optional, targeted feedback from numeric phase measurements using Google Gemini.
- **Browser interface:** upload a short video, inspect the annotated playback and phase breakdown, and download a CSV report or annotated clip.
- **Desktop interface:** the original Python application also supports webcam input and video playback.

## How it works

```mermaid
flowchart LR
    A[Video input] --> B[MediaPipe pose estimation]
    B --> C[Joint-angle calculation]
    C --> D[Shot-phase state machine]
    D --> E[Benchmark feedback]
    E --> F[Annotated video and report]
    E --> G[Optional Gemini coaching]
```

The web interface reuses the original pose detector, measurement functions, phase-detection logic, benchmark feedback, and coaching prompt. The application processes each supported frame and reports the detected phases rather than assigning an unsupported overall shooting score.

## Technology stack

| Technology | Purpose |
| --- | --- |
| Python | Analysis pipeline and application logic |
| MediaPipe | Pose estimation and body landmarks |
| OpenCV | Video processing, skeleton overlays, and annotations |
| NumPy | Vector operations and angle calculations |
| Streamlit | Browser-based user interface |
| Google Gemini API | Optional AI-generated coaching feedback |
| FFmpeg | Browser-compatible annotated video export |

## Getting started

### Browser application

Use Python 3.11 or 3.12. Clone this repository, create a virtual environment, and install dependencies.

```powershell
git clone https://github.com/beanchyn/jumpshot-ai.git
cd jumpshot-ai
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the URL printed by Streamlit in your terminal. On macOS or Linux, use `python3.11 -m venv .venv` and `.venv/bin/python` instead of the Windows Python commands.

Install FFmpeg and add it to your PATH for annotated video playback. Without it, the application can still display the final annotated frame and measurements. The pose model is downloaded on first use.

### Analyzing a shot

1. Upload a short video of a basketball jump shot (MP4 is recommended).
2. Select **Analyze my shot**.
3. Review the annotated playback, measurements, and phase-level feedback.
4. Download the annotated video or measurement report.

The web demo processes up to 15 seconds (or 900 frames), with an upload limit of 25 MB. For best results, record a right-handed shot from the side with the full body in view.

### Optional AI coaching

Core pose analysis and benchmark feedback work without an API key. To enable Gemini coaching, create a local `.streamlit/secrets.toml` file or configure private secrets in Streamlit Community Cloud:

```toml
GEMINI_API_KEY = "your-private-api-key"
GEMINI_MODEL = "an-active-model-id-available-to-your-account"
```

Keep credentials out of Git. Optional coaching sends numeric phase measurements to Gemini only when explicitly requested; it does not send the uploaded video. Configure provider-side quotas before enabling coaching in a public demo.

The original desktop application's setup is documented in [jumpshot/README.md](jumpshot/README.md).

## Repository structure

```text
jumpshot-ai/
├── app.py                   # Browser application
├── requirements.txt         # Python dependencies
├── packages.txt              # Cloud system dependencies
├── .streamlit/config.toml    # Web app settings and theme
├── DEPLOY_WEB.md             # Deployment guide
└── jumpshot/
    ├── main.py               # Original desktop application
    ├── config.py             # Model settings and detection thresholds
    ├── pro_benchmark.json    # Precomputed reference measurements
    ├── pro_data_pipeline.py  # Reference data generation pipeline
    ├── pose/                 # Pose estimation and joint-angle math
    ├── shot/                 # Phase detection, feedback and coaching
    └── display/              # Video annotations and visualization
```

## Deployment

The browser app can be deployed through [Streamlit Community Cloud](https://share.streamlit.io/). Select the `beanchyn/jumpshot-ai` repository, the `main` branch, and `app.py` as the entry point. See [DEPLOY_WEB.md](DEPLOY_WEB.md) for the complete deployment instructions.

## Limitations

JumpShot AI provides approximate 2D pose measurements. Camera angle, visibility, frame rate, and lighting can affect phase detection and joint-angle estimates. The current detector is tuned for right-handed shooting and does not determine whether a basket was made. It is a computer vision and sports analytics project, not a validated professional biomechanics assessment.

Use only videos you have permission to upload.
