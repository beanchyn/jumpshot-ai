# JumpShot AI — recorded-video phase timing

## Confirmed issue

The current deployed sample was tested in both Single person and Shooter Lock modes. The report showed **100% pose coverage, 66 analyzed frames, 2/5 phases (Setup and Dip), 0 completed sequences** in both modes. This indicates that player tracking alone is not the cause of the missing transition.

The existing phase detector uses eight frames of history and four confirmation frames, and requires the elbow to be between 75° and 110° simultaneously with rising hips and elbow to leave Dip. As a result, quick or non-ideal shots can be stuck in Dip, mixing later measurements into that phase. The original detector also expects a lowering wrist or a timeout to recognize follow-through, which can miss a short clip that ends while the arm is held high.

## Changes

The new optional recorded-video detector is a subclass of the existing ShotPhaseDetector. Its update method and all original landmark, angle, benchmark, phase-aggregation, and coaching calculations are inherited/unchanged.

- Uses FPS-adjusted shorter history and confirmation windows, and consecutive evidence.
- Allows Drive when observable coordinated upper-body and lower-body lift supports it, rather than requiring a perfect pocket angle at the exact same time as both rising signals.
- Recognizes held follow-through after Release when the high, extended wrist settles; it does not label a follow-through merely because a timeout elapsed.
- Displays incomplete phase recognition explicitly, and includes an optional CSV of frame-by-frame phase cues for troubleshooting.
- Keeps Original (strict) selectable under Phase detection settings. Live webcam and the original desktop application continue to use the original detector.

The new timing rules are heuristic and were tested on synthetic feature sequences. They do not guarantee that all five phases will be found in every clip, or on the current sample before deployed testing. A phase that is not supported by sufficient evidence remains unobserved. The current sample is filmed from an angled side/rear perspective and can still yield occluded or distorted 2D measurements.

## Install

Extract this ZIP into the existing repository root, keeping the existing original project, `shooter_lock.py`, sample videos, requirements and Streamlit configuration. Replace `app.py`. Do not overwrite the original `jumpshot/shot/phase_detector.py`.

The update includes only:
- `app.py`
- `video_phase_timing.py`
- `tests/test_video_phase_timing.py`
- this guide

From the repo root, run:

```powershell
git status
git add app.py video_phase_timing.py tests/test_video_phase_timing.py PHASE_TIMING_UPDATE.md
git commit -m "Improve recorded shot phase timing"
git push origin main
```

Streamlit should update the existing demo automatically. Refresh it, choose Try the sample, select Video-aware (recommended) under Phase detection settings, then analyze. If fewer than five phases are observed, expand Phase timing diagnostics and download the CSV for debugging.

## Verification

Python compilation passed; seven new synthetic timing tests and six existing shooter-lock tests passed. An isolated integration test confirmed that the app selects the original detector for webcam, preserves measured angle values, and writes valid diagnostic CSV rows. Actual MediaPipe inference with the updated phase timing must still be tested on Streamlit after the push.
