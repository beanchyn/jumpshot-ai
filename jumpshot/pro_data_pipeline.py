# pro_data_pipeline.py

import cv2
import json
import os
import numpy as np
from pose.landmarker     import download_model, create_landmarker, detect
from pose.angles         import calculate_angle
from shot.phase_detector import ShotPhaseDetector

CLIPS_FOLDER = r"d:\Downloads\jumpshot\jumpshot_clips"
RAW_DATA_PATH  = "pro_raw_data.json"
BENCHMARK_PATH = "pro_benchmark.json"

# ─────────────────────────────────────────
# STEP 1: extract keypoints from every clip
# ─────────────────────────────────────────

# use a faster detector for short clips — fewer confirm frames needed
PIPELINE_CONFIRM_FRAMES = 2  # instead of default 4

def extract_clip(video_path, player_name, shot_id, landmarker):
    cap       = cv2.VideoCapture(video_path)
    detector = ShotPhaseDetector(confirm_frames=2)  # faster transitions for short clips
    frames    = []
    frame_num = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        result   = detect(landmarker, frame)

        if result.pose_landmarks:
            lm    = result.pose_landmarks[0]
            phase = detector.update(lm, w, h)

            def visible(index, threshold=0.5):
                """Check if a landmark is actually visible in this frame."""
                return lm[index].visibility > threshold

            # only calculate elbow angle if the full arm is visible
            elbow_angle = None
            if visible(12) and visible(14) and visible(16):
                shoulder    = [lm[12].x, lm[12].y]
                elbow       = [lm[14].x, lm[14].y]
                wrist       = [lm[16].x, lm[16].y]
                elbow_angle = calculate_angle(shoulder, elbow, wrist)

            # only calculate knee angle if the full leg is visible
            knee_angle = None
            if visible(24) and visible(26) and visible(28):
                hip        = [lm[24].x, lm[24].y]
                knee       = [lm[26].x, lm[26].y]
                ankle      = [lm[28].x, lm[28].y]
                knee_angle = calculate_angle(hip, knee, ankle)

            # only calculate foot stagger if both feet are visible
            foot_stagger = None
            if visible(31) and visible(32):
                foot_stagger = abs(lm[32].x - lm[31].x)

            # only save the frame if we got at least one useful measurement
            # no point storing a frame with zero data
            if any(v is not None for v in [elbow_angle, knee_angle, foot_stagger]):
                frame_data = {
                    "player":  player_name,
                    "shot_id": shot_id,
                    "frame":   frame_num,
                    "phase":   phase,
                }
                # only add metrics we actually have — None values get skipped
                if elbow_angle  is not None: frame_data["elbow_angle"]  = elbow_angle
                if knee_angle   is not None: frame_data["knee_angle"]   = knee_angle
                if foot_stagger is not None: frame_data["foot_stagger"] = foot_stagger

                frames.append(frame_data)

        frame_num += 1

    cap.release()
    return frames

def process_all_clips(clips_folder, landmarker):
    all_frames = []

    for filename in sorted(os.listdir(clips_folder)):
        # handle both .mov and .mp4
        if not filename.endswith(".mov") and not filename.endswith(".mp4"):
            continue

        # handles both "kd_shot1.mov" and "kd_shot_01.mp4"
        player_name = filename.split("_shot")[0]
        shot_id     = filename.rsplit(".", 1)[0]  # removes the extension
        video_path  = os.path.join(clips_folder, filename)

        print(f"Processing {filename}...")
        frames = extract_clip(video_path, player_name, shot_id, landmarker)
        all_frames.extend(frames)

        phases_seen = set(f["phase"] for f in frames)
        print(f"  {len(frames)} frames — phases detected: {phases_seen}")

    return all_frames


# ─────────────────────────────────────────────────────────────
# STEP 2: crunch the raw data into ideal ranges per phase
# ─────────────────────────────────────────────────────────────

def build_benchmark(all_frames):
    phases  = ["setup", "dip", "drive", "release", "follow_through"]
    metrics = ["elbow_angle", "knee_angle", "foot_stagger"]

    benchmark = {}

    for phase in phases:
        phase_frames = [f for f in all_frames if f["phase"] == phase]

        if not phase_frames:
            print(f"  Warning: no frames found for phase '{phase}' — skipping")
            continue

        benchmark[phase] = {}

        for metric in metrics:
            # only grab frames that actually have this metric
            values = [f[metric] for f in phase_frames if metric in f]

            if len(values) < 5:
                # not enough data to build a reliable range — skip this metric
                print(f"  Warning: only {len(values)} frames for {phase}/{metric} — skipping")
                continue

            arr  = np.array(values)
            mean = float(np.mean(arr))
            std  = float(np.std(arr))

            benchmark[phase][metric] = {
                "mean":         round(mean, 1),
                "std":          round(std, 1),
                "ideal_min":    round(mean - std, 1),
                "ideal_max":    round(mean + std, 1),
                "sample_count": len(values),
            }
            print(f"  {phase}/{metric}: {len(values)} frames, "
                  f"ideal {round(mean-std,1)}–{round(mean+std,1)}")

        players = set(f["player"] for f in phase_frames)
        print(f"  {phase}: {len(phase_frames)} total frames from {players}")

    return benchmark


# ──────────────────────────────────────────────────
# RUN — this only executes when you run this file
# directly (python pro_data_pipeline.py), never when
# it gets imported by another file
# ──────────────────────────────────────────────────
if __name__ == "__main__":
    download_model()
    landmarker = create_landmarker()

    print("=" * 50)
    print("STEP 1 — Extracting keypoints from all clips")
    print("=" * 50)
    all_frames = process_all_clips(CLIPS_FOLDER, landmarker)
    print(f"\nTotal frames extracted: {len(all_frames)}")

    # save raw frame data — useful for debugging or reprocessing later
    with open(RAW_DATA_PATH, "w") as f:
        json.dump(all_frames, f, indent=2)
    print(f"Saved raw data -> {RAW_DATA_PATH}")

    print("\n" + "=" * 50)
    print("STEP 2 — Building benchmark profiles")
    print("=" * 50)
    benchmark = build_benchmark(all_frames)

    with open(BENCHMARK_PATH, "w") as f:
        json.dump(benchmark, f, indent=2)
    print(f"Saved benchmark -> {BENCHMARK_PATH}")

    print("\n=== BENCHMARK SUMMARY ===")
    for phase, metrics in benchmark.items():
        print(f"\n{phase.upper()}")
        for metric, stats in metrics.items():
            print(f"  {metric:15} ideal {stats['ideal_min']:6}–{stats['ideal_max']:6}"
                  f"  mean {stats['mean']:6}  n={stats['sample_count']}")