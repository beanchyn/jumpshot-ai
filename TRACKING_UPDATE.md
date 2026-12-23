# JumpShot AI — full-body sample and video preview update

This is a follow-up to the Shooter Lock update. The original desktop application, joint-angle calculations, phase detector, benchmark feedback, coaching prompt, shooter lock implementation and webcam implementation remain unchanged. No new Python dependencies are needed. Keep using Python 3.11 on Streamlit.

## What's included

- `app.py`: sample preview opens by default and uses inline browser video data instead of Streamlit's standard video endpoint for small clips. Both Blob and data URL playback are tried; a poster and download option provide fallbacks. Annotated playback also uses the improved player.
- `jumpshot/sample.mp4`: new 2.2-second full-body practice shot (source time approximately 16.0–18.17 seconds), cropped to remove unnecessary ceiling and floor, muted, kept at 30 fps with no speed change. H.264, 360×432, about 150 KB. This is the file that MediaPipe analyzes.
- `jumpshot/sample.webm`: browser-compatible VP9 version of the same shot (about 87 KB); it is used as the preferred preview format, with MP4 as an alternative.
- This updated guide.

The sample defaults to Single person (faster) because the shooter is alone in view. It may still be analyzed using Shooter lock; the marker is preset on the upper torso. Crowded uploaded clips continue to default to Shooter lock. The shot is captured from an angled side/rear view, rather than a perfectly side-on camera, so some 2D joint measurements may still be imperfect. Original sample footage attribution/permission should be confirmed for public use.

## Install

Extract the ZIP into the root of your existing `jumpshot-ai-github` repository (the folder containing `.git` and `jumpshot/`). Replace the matching files, not the existing directory. Preserve the existing `shooter_lock.py`, requirements, packages.txt, original code and Streamlit settings from the prior update.

```powershell
git status
git add app.py jumpshot/sample.mp4 jumpshot/sample.webm TRACKING_UPDATE.md
git commit -m "Improve sample clip and browser playback"
git push origin main
```

Streamlit Community Cloud should update the existing app. No new deployment is required. Refresh the page, choose Try the sample, and press Play, then Analyze my shot.

## Verification

The trimmed clips were decoded successfully with FFmpeg; both have 66 frames at 30 fps and contain no audio. Python syntax and the six existing synthetic shooter-lock tests pass. An isolated player test verified the exact inline encoded video bytes, thumbnail markup, fallback order, metadata status and failure status. The actual browser playback on Streamlit and MediaPipe analysis of the new clip have not been tested end-to-end; test both after the push.
