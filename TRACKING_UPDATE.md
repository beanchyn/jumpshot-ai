# JumpShot AI — Shooter Lock + sample

This update replaces the web entry point only and adds a web-only shooter association module. It leaves your original desktop program, pose angle calculations, phase detector, benchmark rules, coaching prompt, and live webcam implementation unchanged. No dependency changes are needed. Keep your deployed Python 3.11 environment.

## Install

Extract the contents of this ZIP directly into the existing `jumpshot-ai-github` repository (the folder containing `.git` and `jumpshot/`). Allow the archive to replace `app.py`; merge, do not delete, the existing `jumpshot` folder.

The update includes:
- `app.py` — updated Streamlit UI and analysis integration.
- `shooter_lock.py` — multi-pose detection and conservative subject association.
- `jumpshot/sample.mp4` — your authorized 8.8-second sample (H.264, about 0.85 MB, muted).
- `tests/test_web_shooter_lock.py` — six synthetic tests.
- This guide.

Run locally (with the same existing environment) if desired:

```powershell
python -m unittest discover -s tests -p test_web_shooter_lock.py
python -m streamlit run app.py
```

Push from the repository root:

```powershell
git status
git add app.py shooter_lock.py jumpshot/sample.mp4 tests/test_web_shooter_lock.py TRACKING_UPDATE.md
git commit -m "Add shooter lock tracking and sample demo"
git push origin main
```

Streamlit Community Cloud should update the existing deployment automatically. Reboot the app from Streamlit if it does not refresh. No new deployment is required.

## Try it

1. Open Video upload / sample and select Try the sample.
2. Leave Shooter lock selected. The marker is preset on the blue jersey in the sample's first frame. For other videos, adjust the two marker sliders so the marker sits on the shooter's upper chest.
3. Click Analyze my shot. Check the tracking overlay, coverage, skipped frames, and measured feedback.
4. For solo videos, Single person (faster) uses the original single-pose inference path. Live camera behavior is unchanged.

The sample is a close-up from the supplied file named “Steph Curry Slow Motion Shooting Compilation — Scot Shot Basketball.” It is included with the user's permission to share. It demonstrates tracking in a crowded scene but does not show the shooter's feet clearly; it is not a full-body technique demonstration. A future full-body, normal-speed clip would be ideal for demonstrating all five phases and stance measurements.

## How shooter lock works

It uses the existing MediaPipe model, in VIDEO mode, with up to three pose candidates. It selects a candidate near the starting marker and follows upper-torso position, apparent scale, motion and clothing color. Ambiguous matches or missing poses are not passed to the original phase detector or angle equations. A loss lasting over 0.9 seconds ends the lock rather than automatically assigning the track to a different player; restart with a clearer clip or adjust the marker.

This is a conservative heuristic, not guaranteed person re-identification. Same-colored clothing, overlapping players, abrupt shot changes, severe occlusion or missed landmarks can still cause errors, and stricter tracking can decrease coverage. Detecting multiple poses may cost more CPU than the solo mode.

## Verification

The new Python files compile. Six synthetic association tests passed, and a separate isolated integration test confirmed that the selected unmodified landmark list (not a background pose or rejected frame) reaches the original measurement logic. The bundled MP4 was checked with FFprobe. End-to-end MediaPipe inference, real pose association on the sample, browser playback, and deployment performance still need checking after the push. The sample's marker is set visually, not calibrated from a completed inference run.
