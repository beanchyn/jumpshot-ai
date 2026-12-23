# JumpShot AI — portfolio web demo

This is the redesigned browser demo for your existing repository, not a replacement for the original desktop app. If your Streamlit demo is already deployed, replace only the files included in this update (app.py, requirements.txt, and DEPLOY_WEB.md). Do not replace your original jumpshot directory or change the Python 3.11 deployment.

## What's improved

- Dark sports-analysis interface, responsive cards and readable native controls.
- Browser webcam mode with live annotated pose tracking via WebRTC.
- H.264 annotated video encoded and checked before playback; inline Blob-backed player for typical clips, plus download and tracked-frame alternatives.
- Phase feedback uses valid measurements from each observed phase and reports missing joints separately.
- Clear source selection, optional preview and processing progress.
- Annotated video, phase breakdown, readable coverage statistics and downloadable CSV.
- Optional coaching runs separately using already-computed measurements.
- The web wrapper uses the desktop application's original running phase-aggregation approach and imports its original coaching prompt. Your original detector, joint-angle functions, benchmark feedback, overlay functions and desktop files remain unchanged.

## 1. Add the files

Extract this ZIP to your existing repository root (the directory that already contains the `jumpshot` folder). Include the hidden `.streamlit` directory and `.gitignore`. Merge ignore rules if you already have a gitignore.

Expected layout:

```
jumpshot-ai/
├── app.py
├── requirements.txt
├── packages.txt
├── .streamlit/config.toml
├── .gitignore
├── DEPLOY_WEB.md
└── jumpshot/
    ├── main.py
    ├── README.md
    ├── config.py
    ├── pro_benchmark.json
    ├── pose/
    ├── shot/
    ├── display/
    └── sample.mp4             # optional: add a short permitted shot clip
```

For a recruiter-friendly demo, add an MP4 (full-body, side-view, right-handed shot, ideally 5–10 seconds) at `jumpshot/sample.mp4`. It will appear as an optional sample input. Only use footage you own or have permission to share.

## 2. Test on your computer

Use Python 3.11 or 3.12. From the repository root:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Install FFmpeg separately on Windows and make sure it is on PATH if you want browser-compatible annotated playback. Otherwise the app still provides a final frame and measurements. The first analysis downloads the same heavy MediaPipe model used by your original project.

Test with a short MP4, check the phase summary and overlay, then test with a clip where no pose is visible. The browser app uses the existing detector, benchmark and drawing code; it intentionally does not save session history to a shared server file. It supports uploads and live browser webcam tracking. Webcam sessions are not recorded; the final annotated frame and measurements are retained in the session. The original desktop program remains unchanged.

## 3. Commit and push

```bash
git add app.py requirements.txt packages.txt .streamlit/config.toml .gitignore DEPLOY_WEB.md
git commit -m "Add browser-based JumpShot AI demo"
git push origin main
```

If you added a sample, also include `git add jumpshot/sample.mp4` before committing.

## 4. Deploy with Streamlit Community Cloud

Visit https://share.streamlit.io/ and connect your GitHub account. Choose Create app, then select an existing app/repository.

- Repository: beanchyn/jumpshot-ai
- Branch: main
- Main file path: app.py
- App URL: choose an available custom subdomain
- Advanced settings: Python 3.11 (or 3.12)

Click Deploy. Check the live link in an incognito window and try both a sample and an uploaded video. Free hosted apps may sleep, and pose processing can take time.

## 5. Optional Gemini coaching

The core benchmark feedback works without credentials. This is intentional for a public portfolio demo.

To enable optional Gemini-generated coaching, configure these in the deployment's private Secrets / Advanced settings, substituting an active model available to your Gemini account:

```toml
GEMINI_API_KEY = "YOUR_PRIVATE_KEY"
GEMINI_MODEL = "YOUR_AVAILABLE_MODEL_ID"
```

Never put a real API key into a public commit or share it in a portfolio link. The app only sends numeric phase measurements if the visitor clicks Get AI coaching after successful analysis. It reuses those measurements rather than analyzing the clip again. It has a simple in-process cap of 10 requests per hour, but it resets on app restart; use provider-side limits and monitor costs before enabling it publicly. To keep the demo free of API costs, leave the two settings absent.

## 6. Live browser camera

After pushing the updates, select Live camera, click Start in the video component and allow browser camera access. Position the camera so the shooting hand and feet are in frame. Stop the camera after a shot and review its measurements; a session is capped at 60 seconds.

The WebRTC transport uses a STUN server by default. Some networks and Streamlit Community Cloud deployments also require a TURN relay. If the video stays on Connecting, create a TURN key using a provider such as Cloudflare Realtime TURN and configure the two server-side values below in Streamlit Secrets; never commit them to Git. Review provider usage limits and pricing before enabling. Streamlit-webrtc obtains short-lived browser connection credentials.

```toml
CLOUDFLARE_TURN_KEY_ID = "your-turn-key-id"
CLOUDFLARE_TURN_KEY_API_TOKEN = "your-turn-key-api-token"
```

Provider documentation: https://developers.cloudflare.com/realtime/turn/

If a TURN provider is configured, WebRTC traffic can be relayed through that provider. Audio is disabled. You can still use upload/sample mode without a TURN service.

## 7. Portfolio links

Link the real deployed URL as "Try Live Demo" and keep the GitHub repo as "View Source". The Streamlit address is assigned after successful deployment.

## Verification status

The web add-on was written against the repository's observed Python module interfaces. Python syntax, archive contents, isolated reporting and UI state-flow tests, and FFmpeg encoding were checked. The live WebRTC connection and original MediaPipe inference require testing in the deployed application; hosted network traversal may require a TURN relay.
