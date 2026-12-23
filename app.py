"""Browser interface for Brandon Chyn's existing JumpShot AI project."""
from __future__ import annotations

import base64
import copy
import csv
import io
import hashlib
import json
import logging
import math
import os
from pathlib import Path
from html import escape
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import urlretrieve

import cv2
import numpy as np
import streamlit as st

from shooter_lock import ShooterLock, create_multi_pose, detect_multi
from video_phase_timing import video_detector_type

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "jumpshot"
sys.path.insert(0, str(PROJECT))

import config
from config import MODEL_URL
from pose import landmarker
from pose.angles import analyze_frame, calculate_angle
from shot.phase_detector import ShotPhaseDetector

VideoPhaseDetector = video_detector_type(ShotPhaseDetector, config)
from shot import feedback
from display.overlay import (
    draw_landmarks, draw_angle_label, draw_phase_banner, draw_feedback,
)

# The original feedback module reads the benchmark relative to the working
# directory. Explicitly locate it so this web entry point works from repo root.
benchmark_path = PROJECT / "pro_benchmark.json"
if benchmark_path.is_file():
    with benchmark_path.open(encoding="utf-8") as source:
        feedback.PRO_BENCHMARK = json.load(source)

MAX_BYTES = 25 * 1024 * 1024
MAX_SECONDS = 15
MAX_FRAMES = 900
PHASES = ["setup", "dip", "drive", "release", "follow_through"]
SAMPLE = PROJECT / "sample.mp4"
SAMPLE_WEBM = PROJECT / "sample.webm"

st.set_page_config(page_title="JumpShot AI | Shooting Form Analyzer",
                   page_icon="🏀", layout="wide")

@st.cache_resource
def resources():
    # Share only the download path and execution locks, never a user's video,
    # the phase detector, or a MediaPipe instance.
    return {"model_lock": threading.Lock(),
            "analysis_slot": threading.BoundedSemaphore(1),
            "coach_lock": threading.Lock(), "coach_calls": []}

def model_ready(shared):
    path = Path(tempfile.gettempdir()) / "jumpshot_models" / "pose_landmarker_heavy.task"
    with shared["model_lock"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or path.stat().st_size == 0:
            temporary = path.with_suffix(".download")
            try:
                urlretrieve(MODEL_URL, temporary)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        landmarker.MODEL_PATH = str(path)

# The same original functions are called by uploads and webcam frames.
# Only reporting, video transport, and resource management are web-specific.
NEEDED = {"setup": "foot_stagger", "dip": "knee_angle",
          "drive": "elbow_angle", "release": "elbow_angle"}
MISSING = {
    "setup": "Feet not visible — keep both feet and your full stance in frame.",
    "dip": "Knee angle unavailable — include your hip, knee and ankle in frame.",
    "drive": "Elbow angle unavailable — show your shooting shoulder, elbow and wrist during the drive.",
    "release": "Elbow angle unavailable — keep the shooting arm visible through full extension.",
}
MAX_LIVE_SECONDS = 60
MAX_INLINE_BYTES = 15 * 1024 * 1024
logger = logging.getLogger(__name__)

def rule_messages(angles, phase):
    needed = NEEDED.get(phase)
    if needed and needed not in angles:
        return [(MISSING[phase], (180, 180, 180))]
    return feedback.generate_feedback(angles, phase)

def phase_report(phase_data, observed):
    """Report the existing coaching rules using valid phase measurements.

    Visibility warnings are shown only when the required measurement is absent
    from the entire detected phase, not because they occurred frequently.
    """
    messages = {}
    for phase in PHASES:
        if phase not in observed:
            continue
        data = phase_data.get(phase, {})
        rows = rule_messages(data, phase)
        text = " ".join(message for message, _ in rows)
        if text:
            messages[phase] = text
    return messages

TRACE_HEADER = [
    "frame", "time_s", "phase", "hip_delta", "elbow_delta", "wrist_delta",
    "detector_mean_knee_deg", "detector_elbow_deg", "wrist_minus_shoulder_y",
    "measured_knee_deg", "measured_elbow_deg", "right_arm_min_visibility",
    "right_leg_min_visibility", "confirmation_count",
]


def trace_frame(detector, points, phase, frame, fps, angles):
    """Record numerical phase cues for diagnosis, without storing footage."""
    def delta(history):
        return round(float(history[-1] - history[0]), 6) if len(history) >= 2 else ""
    def visibility(indices):
        values = [getattr(points[i], "visibility", None) for i in indices]
        return round(min(values), 4) if all(v is not None and math.isfinite(v) for v in values) else ""
    shoulder, elbow, wrist = (points[i] for i in (12, 14, 16))
    elbow_angle = calculate_angle([shoulder.x, shoulder.y], [elbow.x, elbow.y], [wrist.x, wrist.y])
    knees = detector.knee_angle_history
    return [
        frame, round(frame / fps, 4), phase, delta(detector.hip_y_history),
        delta(detector.elbow_y_history), delta(detector.wrist_y_history),
        round(float(sum(knees)/len(knees)), 3) if knees else "",
        round(float(elbow_angle), 3) if elbow_angle is not None else "",
        round(float(wrist.y - shoulder.y), 6), angles.get("knee_angle", ""),
        angles.get("elbow_angle", ""), visibility((12,14,16)),
        visibility((24,26,28)), detector.candidate_count,
    ]


def phase_trace_csv(rows):
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(TRACE_HEADER)
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")


class ShotAnalyzer:
    """One stateful pose model and original shot detector per analysis."""
    def __init__(self, shared, *, shooter_seed=None, fps=30, video_timing=False, record_trace=False):
        model_ready(shared)
        self.lock = ShooterLock(shooter_seed) if shooter_seed is not None else None
        self.pose = (create_multi_pose(landmarker.MODEL_PATH) if self.lock
                     else landmarker.create_landmarker())
        self.fps = fps
        self.last_timestamp = -1
        self.skipped_frames = 0
        self.detector = VideoPhaseDetector(fps) if video_timing else ShotPhaseDetector()
        self.video_timing = video_timing
        self.trace = [] if record_trace else None
        self.phase_data = {}
        self.observed = set()
        self.phase_frames = {}
        self.metric_hits = {}
        self.frames = self.pose_frames = self.shots = 0
        self.previous_phase = "idle"
        self.last_frame = None

    def process(self, frame):
        h, w = frame.shape[:2]
        if self.lock is not None:
            time_s = self.frames / self.fps
            timestamp = max(self.last_timestamp + 1, round(time_s * 1000))
            self.last_timestamp = timestamp
            poses = [] if self.lock.expired else detect_multi(self.pose, frame, timestamp)
            points = self.lock.select(poses, frame, time_s)
        else:
            result = landmarker.detect(self.pose, frame)
            points = result.pose_landmarks[0] if result.pose_landmarks else None
        if points is not None:
            self.pose_frames += 1
            phase = self.detector.update(points, w, h)
            angles = analyze_frame(points, w, h)
            draw_landmarks(frame, points, w, h)
            for joint in ("elbow", "knee"):
                if joint + "_angle" in angles and joint + "_pos" in angles:
                    value = float(angles[joint + "_angle"])
                    if math.isfinite(value):
                        draw_angle_label(frame, value, angles[joint + "_pos"])
            draw_phase_banner(frame, phase)
            clean = {key: float(val) for key, val in angles.items()
                     if isinstance(val, (int, float, np.number)) and math.isfinite(float(val))}
            draw_feedback(frame, rule_messages(clean, phase))
            if phase in PHASES:
                self.observed.add(phase)
                self.phase_frames[phase] = self.phase_frames.get(phase, 0) + 1
                hit = self.metric_hits.setdefault(phase, {})
                if clean:
                    stored = self.phase_data.setdefault(phase, {})
                    for key, val in clean.items():
                        hit[key] = hit.get(key, 0) + 1
                        # Exactly the desktop app's original running aggregation.
                        previous = stored.get(key)
                        stored[key] = round((previous + val) / 2, 1) if previous is not None else val
            if phase == "follow_through" and self.previous_phase != phase:
                self.shots += 1
            self.previous_phase = phase
            if self.trace is not None:
                try:
                    self.trace.append(trace_frame(self.detector, points, phase, self.frames, self.fps, clean))
                except Exception:
                    # Optional diagnostics must never interrupt the analysis.
                    logger.debug("Could not record phase trace for frame %s", self.frames, exc_info=True)
                    self.trace.append([self.frames, round(self.frames / self.fps, 4), phase] + [""] * 11)
        else:
            self.skipped_frames += 1
            status = self.lock.status if self.lock else "No pose detected"
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        .5, (255, 255, 255), 2)
            if self.trace is not None:
                self.trace.append([self.frames, round(self.frames / self.fps, 4), "skipped"] + [""] * 11)
        self.last_frame = frame.copy()
        self.frames += 1
        return frame

    def summary(self, *, fps, duration, video=None, limited=False, source="video"):
        if self.frames == 0:
            return None
        return {
            "frame": cv2.cvtColor(self.last_frame, cv2.COLOR_BGR2RGB),
            "video": video, "frames": self.frames, "pose_frames": self.pose_frames,
            "shots": self.shots, "measurements": copy.deepcopy(self.phase_data),
            "observed": set(self.observed), "feedback": phase_report(self.phase_data, self.observed),
            "phase_frames": dict(self.phase_frames),
            "metric_hits": copy.deepcopy(self.metric_hits),
            "fps": fps, "duration": duration, "limited": limited,
            "source": source, "coach": None,
            "shooter_lock": self.lock is not None,
            "skipped_frames": self.skipped_frames,
            "tracking_status": self.lock.status if self.lock else None,
            "video_timing": self.video_timing,
            "phase_trace": copy.deepcopy(self.trace),
        }

    def close(self):
        if self.pose is not None:
            try:
                self.pose.close()
            finally:
                self.pose = None

def resize_frame(frame, max_dimension):
    h, w = frame.shape[:2]
    scale = min(1, max_dimension / max(w, h))
    size = (max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2))
    return cv2.resize(frame, size) if (w, h) != size else frame

def encode_playback(raw_path, final_path):
    """Create H.264 video and verify it has a video stream before serving."""
    if not shutil.which("ffmpeg"):
        logger.warning("ffmpeg is unavailable; annotated playback cannot be encoded")
        return None
    try:
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(raw_path), "-map", "0:v:0", "-an", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "23",
            "-movflags", "+faststart", str(final_path),
        ], capture_output=True, check=True, timeout=90)
        if final_path.stat().st_size <= 0:
            return None
        if shutil.which("ffprobe"):
            probe = subprocess.run([
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=codec_name,pix_fmt:format=duration",
                "-of", "json", str(final_path),
            ], capture_output=True, check=True, timeout=15)
            info = json.loads(probe.stdout)
            stream = info.get("streams", [{}])[0]
            if stream.get("codec_name") != "h264" or float(info["format"]["duration"]) <= 0:
                logger.warning("Invalid annotated video metadata")
                return None
        return final_path.read_bytes()
    except (subprocess.SubprocessError, OSError, ValueError, KeyError, IndexError):
        logger.exception("Annotated playback encoding failed")
        return None

def measure(video_bytes, suffix, progress, *, shooter_seed=None, video_timing=True):
    if len(video_bytes) > MAX_BYTES:
        raise ValueError("Choose a video under 25 MB.")
    shared = resources()
    with tempfile.TemporaryDirectory(prefix="jumpshot_") as folder:
        folder = Path(folder)
        input_path = folder / ("input" + suffix)
        input_path.write_bytes(video_bytes)
        raw_path = folder / "annotated_raw.mp4"
        final_path = folder / "annotated.mp4"
        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            capture.release()
            raise ValueError("This video could not be opened. Try an MP4 (H.264).")
        reported_fps = capture.get(cv2.CAP_PROP_FPS)
        fps = float(reported_fps) if math.isfinite(reported_fps) and 1 <= reported_fps <= 120 else 30.0
        frame_limit = min(MAX_FRAMES, max(1, int(MAX_SECONDS * fps)))
        reported_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        target = min(frame_limit, int(reported_count)) if math.isfinite(reported_count) and reported_count > 0 else frame_limit
        analyzer, writer = None, None
        encoder_failed = False
        try:
            analyzer = ShotAnalyzer(shared, shooter_seed=shooter_seed, fps=fps,
                                    video_timing=video_timing, record_trace=True)
            while analyzer.frames < frame_limit:
                ok, frame = capture.read()
                if not ok:
                    break
                frame = resize_frame(frame, 960)
                h, w = frame.shape[:2]
                if writer is None and not encoder_failed:
                    output_size = (w, h)
                    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, output_size)
                    if not writer.isOpened():
                        writer.release()
                        writer, encoder_failed = None, True
                if writer is not None and (w, h) != output_size:
                    frame = cv2.resize(frame, output_size)
                annotated = analyzer.process(frame)
                if writer is not None:
                    writer.write(annotated)
                if analyzer.frames % 12 == 0:
                    progress(min(.94, analyzer.frames / max(1, target) * .94),
                             f"Analyzing frame {analyzer.frames}…")
        finally:
            capture.release()
            if writer is not None:
                writer.release()
            if analyzer is not None:
                analyzer.close()
        if analyzer is None or not analyzer.frames:
            raise ValueError("No readable video frames were found.")
        progress(.96, "Preparing annotated playback…")
        browser_video = encode_playback(raw_path, final_path) if writer is not None else None
        return analyzer.summary(fps=fps, duration=analyzer.frames / fps,
                                video=browser_video, limited=analyzer.frames >= frame_limit)

class LiveSession:
    """Thread-safe webcam state; WebRTC callbacks never call Streamlit."""
    def __init__(self, shared):
        self.shared = shared
        self.lock = threading.RLock()
        self.analyzer = None
        self.acquired = False
        self.active = False
        self.finished = False
        self.status = "Ready"
        self.started = None
        self.run_id = 0
        self.last_summary = None
        self.last_duration = 0

    def _end(self, status, limited=False):
        try:
            if self.analyzer is not None:
                duration = max(.001, time.monotonic() - self.started)
                self.last_duration = duration
                self.last_summary = self.analyzer.summary(
                    fps=self.analyzer.frames / duration,
                    duration=duration, limited=limited, source="webcam")
                self.analyzer.close()
        finally:
            self.analyzer = None
            if self.acquired:
                self.shared["analysis_slot"].release()
                self.acquired = False
            self.active = False
            self.finished = True
            self.status = status

    def ended(self):
        with self.lock:
            if self.active:
                self._end("Camera session ended")
            # A fresh media track may start when the visitor presses Start again.
            self.finished = False

    def leave_mode(self):
        with self.lock:
            if self.active:
                self._end("Camera session ended")
            self.finished = True

    def process_image(self, image):
        with self.lock:
            if self.finished:
                cv2.putText(image, "Stop and restart for a new session", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
                return image
            if not self.active:
                if not self.shared["analysis_slot"].acquire(blocking=False):
                    self.status = "Analyzer busy. Stop and restart shortly."
                    cv2.putText(image, "Analyzer busy - retry shortly", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
                    self.finished = True
                    return image
                self.acquired = True
                self.started = time.monotonic()
                self.run_id += 1
                self.last_summary = None
                try:
                    self.analyzer = ShotAnalyzer(self.shared)
                    self.active = True
                    self.status = "Tracking"
                except Exception:
                    logger.exception("Webcam pose model could not start")
                    self._end("Camera analysis failed. Try restarting.")
                    return image
            if time.monotonic() - self.started >= MAX_LIVE_SECONDS:
                self._end("60-second session complete", limited=True)
                cv2.putText(image, "Session complete - press Stop", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
                return image
            try:
                return self.analyzer.process(resize_frame(image, 640))
            except Exception:
                logger.exception("Webcam frame analysis failed")
                self._end("Camera analysis stopped due to an error")
                return image

    def frame_callback(self, frame):
        import av
        image = self.process_image(frame.to_ndarray(format="bgr24"))
        processed = av.VideoFrame.from_ndarray(image, format="bgr24")
        processed.pts = frame.pts
        processed.time_base = frame.time_base
        return processed

    def snapshot(self):
        with self.lock:
            if self.analyzer is not None and self.analyzer.frames:
                duration = max(.001, time.monotonic() - self.started)
                return self.run_id, self.analyzer.summary(
                    fps=self.analyzer.frames / duration,
                    duration=duration, source="webcam")
            return self.run_id, self.last_summary

def configured_ice_servers():
    # A provided TURN relay is optional. Otherwise webrtc-streamer uses
    # provider-issued temporary credentials if configured by the app owner.
    value = os.getenv("WEBRTC_ICE_SERVERS_JSON")
    if value:
        try:
            servers = json.loads(value)
            if isinstance(servers, list) and servers:
                return {"iceServers": servers}
        except ValueError:
            logger.warning("Invalid WEBRTC_ICE_SERVERS_JSON")
    if os.getenv("CLOUDFLARE_TURN_KEY_ID") and os.getenv("CLOUDFLARE_TURN_KEY_API_TOKEN"):
        return None  # Allow streamlit-webrtc to retrieve temporary TURN credentials.
    return {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}

def render_live_input():
    # Lazy import keeps upload mode usable even if a WebRTC import fails.
    try:
        from streamlit_webrtc import webrtc_streamer, WebRtcMode
    except ImportError:
        st.error("Live camera dependencies are unavailable. Video uploads still work.")
        return None
    with st.container(key="js_input"):
        st.header("Live camera")
        st.write("Press Start, grant camera permission, and step back so your entire body is visible.")
        st.caption("Camera video is streamed to this server for pose analysis; audio is disabled and the live session is not recorded. A final tracked frame and measurements are retained in your session.")
        if "js_live" not in st.session_state:
            st.session_state["js_live"] = LiveSession(resources())
        live = st.session_state["js_live"]
        rtc = configured_ice_servers()
        options = {"rtc_configuration": rtc} if rtc else {}
        ctx = webrtc_streamer(
            key="js_webrtc",
            mode=WebRtcMode.SENDRECV,
            video_frame_callback=live.frame_callback,
            on_video_ended=live.ended,
            media_stream_constraints={
                "video": {"width": {"ideal": 640}, "height": {"ideal": 480},
                          "frameRate": {"ideal": 24, "max": 30}},
                "audio": False,
            },
            async_processing=True,
            **options,
        )
        st.caption("Live tracking uses the existing MediaPipe model. Stop after one shot to review your report. Sessions are capped at 60 seconds.")
        if rtc and not os.getenv("WEBRTC_ICE_SERVERS_JSON"):
            st.caption("If the camera stays on Connecting, a TURN relay may be needed on this hosted network. Upload mode remains available.")
        if ctx.state.playing:
            st.info("Stop the camera or choose Review measurements to capture your current report.")
            review = st.button("Review measurements", type="primary", width="stretch", key="js_live_review")
            if not review:
                saved = st.session_state.get("js_live_report")
                # A coaching or download rerun must not make a reviewed report disappear.
                return saved[1] if saved and saved[0][0] == live.run_id else None
        run_id, result = live.snapshot()
        if not ctx.state.playing:
            st.caption(live.status)
        if not result:
            return None
        result_key = (run_id, result["frames"])
        saved = st.session_state.get("js_live_report")
        if not saved or saved[0] != result_key:
            st.session_state["js_live_report"] = (result_key, result)
        return st.session_state["js_live_report"][1]

def show_playback(video, *, frame=None, mime="video/mp4",
                  label="Annotated basketball shot playback", alternate=None,
                  poster_bgr=None):
    """Inline browser player avoids dependence on Streamlit media URLs.

    Offer WebM when bundled, H.264 MP4 otherwise, and a data-URL fallback if
    a browser rejects a Blob. Never interpolate untrusted markup or URLs.
    """
    if not video:
        return False
    if mime not in ("video/mp4", "video/webm"):
        raise ValueError("Unsupported video preview format")
    variants = [(mime, video)]
    if alternate and len(video) + len(alternate) <= MAX_INLINE_BYTES:
        variants.insert(0, ("video/webm", alternate))
    if len(video) > MAX_INLINE_BYTES:
        st.video(video, format=mime)
        return True
    formats = json.dumps([{"mime": kind, "data": base64.b64encode(data).decode("ascii")}
                          for kind, data in variants])
    poster_attr = ""
    if poster_bgr is not None:
        ok, jpeg = cv2.imencode(".jpg", poster_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            poster_attr = ' poster="data:image/jpeg;base64,' + base64.b64encode(jpeg.tobytes()).decode("ascii") + '"'
    height = 440 if frame is not None and frame.shape[0] > frame.shape[1] else 350
    html = """<!doctype html><html><head><meta charset="utf-8">
<style>
html,body{margin:0;background:transparent;color:#e9edf3;font:14px system-ui}
video{display:block;width:100%;height:calc(100vh - 52px);background:#101720;border-radius:9px;object-fit:contain}
#status{margin:4px 0;line-height:1.35}
</style>
</head><body><video id="clip" controls playsinline preload="metadata" aria-label=""" + '"' + escape(label, quote=True) + '"' + poster_attr + """></video>
<p id="status" role="status">Loading video preview…</p>
<script>
const video=document.getElementById("clip"), status=document.getElementById("status");
const formats=""" + formats + """;
const sources=[...formats.map(item=>({...item,blob:true})),...formats.map(item=>({...item,blob:false}))];
let index=0,currentUrl=null,timer=null,attempt=0,finished=false;
function cleanup(){
  clearTimeout(timer);
  if(currentUrl){URL.revokeObjectURL(currentUrl);currentUrl=null;}
}
function next(){
  if(finished) return;
  cleanup();
  if(index>=sources.length){
    finished=true;
    status.textContent="Playback unavailable. Download the video below or continue to analysis.";
    return;
  }
  const item=sources[index++],id=++attempt;
  status.textContent="Loading video…";
  const fail=()=>{if(id===attempt&&!finished) next();};
  video.onerror=fail;
  video.onloadedmetadata=()=>{
    if(id===attempt){clearTimeout(timer);status.textContent="";}
  };
  timer=setTimeout(()=>{
    if(id===attempt&&video.readyState===0) fail();
  },7000);
  try {
    if(item.blob){
      const bytes=Uint8Array.from(atob(item.data),c=>c.charCodeAt(0));
      currentUrl=URL.createObjectURL(new Blob([bytes],{type:item.mime}));
      video.src=currentUrl;
    }else{
      video.src="data:"+item.mime+";base64,"+item.data;
    }
    video.load();
  }catch(error){fail();}
}
window.addEventListener("pagehide",cleanup,{once:true});
next();
</script></body></html>"""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        from streamlit.components.v1 import html as iframe_html
        iframe_html(html, height=height, scrolling=False)
    return True

def ai_coach(measurements):
    """Optional, explicit opt-in. Requests send measurements, not video."""
    key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL")
    if not key or not model or not measurements:
        return None
    shared = resources()
    with shared["coach_lock"]:
        now = time.time()
        recent = shared["coach_calls"]
        recent[:] = [timestamp for timestamp in recent if now - timestamp < 3600]
        if len(recent) >= 10:
            return "AI coaching is temporarily at capacity. See the phase feedback below."
        recent.append(now)
    try:
        from google import genai
        client = genai.Client(api_key=key)
        # Reuse Brandon's original coaching prompt rather than changing it.
        from shot.llm_feedback import build_prompt
        prompt = build_prompt(measurements)
        response = client.models.generate_content(model=model, contents=prompt)
        return (response.text or "").strip() or "AI coaching returned no text. Your measured feedback is still available."
    except Exception:
        logger.exception("Gemini coaching failed")
        return "AI coaching is currently unavailable. Your measured feedback is still available."

PHASE_LABELS = {
    "setup": "Setup",
    "dip": "Dip",
    "drive": "Drive",
    "release": "Release",
    "follow_through": "Follow-through",
}
METRIC_LABELS = {
    "elbow_angle": "Elbow angle",
    "knee_angle": "Knee angle",
    "foot_stagger": "Foot stagger",
}

def metric_label(key):
    return METRIC_LABELS.get(key, key.replace("_", " ").capitalize())

def metric_display(key, value):
    if "angle" in key:
        return f"{value:.1f}°"
    return f"{value:.3f} (normalized)"

def report_csv(result):
    """Create a text-first, accessible report without reprocessing video."""
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["Phase", "Metric", "Value", "Unit", "Feedback"])
    for phase in PHASES:
        metrics = result["measurements"].get(phase, {})
        message = result["feedback"].get(phase, "")
        if metrics:
            for key, value in metrics.items():
                writer.writerow([PHASE_LABELS[phase], metric_label(key), value,
                                 "degrees" if "angle" in key else "normalized", message])
        elif message:
            writer.writerow([PHASE_LABELS[phase], "", "", "", message])
    return output.getvalue().encode("utf-8-sig")

def inject_styles():
    # Theme sets all core widget colors; CSS is restricted to the app's own
    # named containers for visual emphasis, not replacements for native controls.
    st.markdown(
        """
        <style>
        .st-key-js_hero {
            background: radial-gradient(ellipse at 100% 5%, rgba(255, 142, 72, .13), transparent 62%);
            border: 1px solid #344251;
            border-left: 4px solid #FF9B56;
            border-radius: 18px;
            padding: clamp(1rem, 3vw, 2.25rem);
        }
        .st-key-js_hero h1 {
            font-size: clamp(2.2rem, 5vw, 3.8rem) !important;
            line-height: 1.07;
            letter-spacing: -.045em;
            margin-bottom: .15em;
        }
        .st-key-js_hero p { max-width: 62ch; line-height: 1.65; }
        .st-key-js_input, .st-key-js_guide,
        .st-key-js_playback, .st-key-js_feedback, .st-key-js_coach {
            background: rgba(132, 151, 169, .055);
            border: 1px solid #344251;
            border-radius: 14px;
            padding: 1.15rem;
        }
        .st-key-js_input h2, .st-key-js_guide h2,
        .st-key-js_playback h2, .st-key-js_feedback h2,
        .st-key-js_coach h2 {font-size: 1.25rem; letter-spacing: -.014em;}
        .st-key-js_metrics {
            background: rgba(132, 151, 169, .055);
            border: 1px solid #344251;
            border-radius: 14px;
            padding: .85rem 1.15rem;
        }
        .st-key-js_metrics [data-testid="stMetricValue"] {
            font-size: clamp(1.65rem, 2.7vw, 2.2rem);
            font-variant-numeric: tabular-nums;
        }
        .st-key-js_metrics [data-testid="stMetricLabel"] {
            white-space: normal;
        }
        .st-key-js_analyze button {
            background: #FF9B56 !important;
            color: #111B25 !important;
            border: 1px solid #FFB27E !important;
            font-weight: 700;
            min-height: 3rem;
        }
        .st-key-js_analyze button:disabled {
            background: #263441 !important;
            color: #B6C2CE !important;
            border-color: #415262 !important;
        }
        .st-key-js_input button:focus-visible,
        .st-key-js_playback button:focus-visible,
        .st-key-js_coach button:focus-visible {
            outline: 3px solid #FFBB87 !important;
            outline-offset: 3px !important;
        }
        .st-key-js_input video, .st-key-js_playback video {border-radius: 9px;}
        @media (max-width: 640px) {
            .st-key-js_input, .st-key-js_guide, .st-key-js_playback,
            .st-key-js_feedback, .st-key-js_coach, .st-key-js_metrics {
                padding: .85rem;
            }
        }
        @media (prefers-reduced-motion: reduce) {
            .st-key-js_input button, .st-key-js_playback button,
            .st-key-js_coach button { transition: none !important; }
        }
        </style>
        """, unsafe_allow_html=True
    )

def first_video_frame(video_bytes, suffix):
    """Read one preview frame without retaining the uploaded video on disk."""
    with tempfile.TemporaryDirectory(prefix="jumpshot_preview_") as folder:
        path = Path(folder) / ("preview" + suffix)
        path.write_bytes(video_bytes)
        capture = cv2.VideoCapture(str(path))
        try:
            ok, frame = capture.read()
            return resize_frame(frame, 480) if ok else None
        finally:
            capture.release()


def preview_frame(video_bytes, suffix, digest):
    """Reuse only the current video's preview in the current session."""
    if st.session_state.get("js_preview_digest") != digest:
        st.session_state["js_preview_digest"] = digest
        st.session_state["js_preview_frame"] = first_video_frame(video_bytes, suffix)
    return st.session_state.get("js_preview_frame")


def render_shooter_target(video_bytes, suffix, source, digest):
    """Accessible selection via keyboard-operable, percentage-based sliders."""
    is_sample = source == "Try the sample"
    modes = ["Shooter lock", "Single person (faster)"]
    mode = st.radio("Tracking mode", modes, index=1 if is_sample else 0,
                    help="Shooter lock is intended for clips with other people in view.",
                    key="js_target_mode_sample" if is_sample else "js_target_mode_upload",
                    horizontal=True)
    if mode != "Shooter lock":
        st.caption("Best when only the shooter is visible.")
        return None, True
    st.caption("Place the marker on the shooter's upper chest in the first frame. "
               "Uncertain matches will be skipped instead of analyzing another person.")
    if is_sample:
        st.caption("Sample: the starting marker is preset on the shooter's upper torso.")
    # New video's marker resets to its own defaults. No global data cache.
    if st.session_state.get("js_marker_digest") != digest:
        st.session_state["js_marker_digest"] = digest
        st.session_state["js_marker_x"] = 33 if is_sample else 50
        st.session_state["js_marker_y"] = 43 if is_sample else 40
    # Streamlit removes widget keys when a different mode hides those controls.
    if "js_marker_x" not in st.session_state:
        st.session_state["js_marker_x"] = 33 if is_sample else 50
    if "js_marker_y" not in st.session_state:
        st.session_state["js_marker_y"] = 43 if is_sample else 40
    preview = preview_frame(video_bytes, suffix, digest)
    if preview is None:
        st.warning("Could not read the first frame. Try a different video or Single person mode.")
        return None, False
    x, y = st.columns(2)
    px = x.slider("Marker from left (%)", 0, 100, key="js_marker_x")
    py = y.slider("Marker from top (%)", 0, 100, key="js_marker_y")
    marked = preview.copy()
    h, w = marked.shape[:2]
    center = (min(w-1, round(px * w / 100)), min(h-1, round(py * h / 100)))
    cv2.circle(marked, center, 12, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.circle(marked, center, 12, (86, 155, 255), 2, cv2.LINE_AA)
    cv2.drawMarker(marked, center, (255, 255, 255), cv2.MARKER_CROSS, 12, 2)
    st.image(cv2.cvtColor(marked, cv2.COLOR_BGR2RGB),
             caption=f"Starting target: {px}% from left, {py}% from top.", width=min(320, w))
    st.caption("Crowded clips can take longer. Keep the whole shooter in view for complete measurements.")
    return (px / 100, py / 100), True


def render_input():
    """Present one clear source at a time; return bytes only for a valid file."""
    with st.container(key="js_input"):
        st.header("Your shot")
        sample_available = SAMPLE.is_file() and 0 < SAMPLE.stat().st_size <= MAX_BYTES
        source = "Upload a video"
        if sample_available:
            source = st.radio(
                "Video source", ["Try the sample", "Upload a video"],
                horizontal=True, key="js_source",
            )
        if source == "Try the sample":
            video_bytes, suffix, name = SAMPLE.read_bytes(), ".mp4", "Sample shot"
        else:
            uploaded = st.file_uploader(
                "Choose a basketball shot video", type=["mp4", "mov", "avi", "webm"],
                help="Recommended: a 5–10 second MP4 recorded from the side.",
                key="js_upload",
            )
            if uploaded is None:
                video_bytes, suffix, name = None, ".mp4", ""
            else:
                video_bytes = uploaded.getvalue()
                suffix = Path(uploaded.name).suffix.lower()
                name = uploaded.name

        valid = video_bytes is not None and 0 < len(video_bytes) <= MAX_BYTES
        if video_bytes is not None and not valid:
            st.error("Choose a nonempty video under 25 MB.")
        digest = hashlib.sha256(video_bytes).hexdigest() if valid else None
        is_sample = source == "Try the sample"
        if valid:
            st.text(name)
            size_mb = len(video_bytes) / (1024 * 1024)
            st.caption("2.2 seconds · Full-body left-wing shot" if is_sample
                       else f"{size_mb:.1f} MB · Up to 15 seconds analyzed")
            if suffix in (".mp4", ".webm"):
                with st.expander("Preview sample shot" if is_sample else "Preview original video", expanded=is_sample):
                    still = preview_frame(video_bytes, suffix, digest)
                    webm = SAMPLE_WEBM.read_bytes() if is_sample and SAMPLE_WEBM.is_file() else None
                    show_playback(video_bytes, frame=still, poster_bgr=still,
                                  mime="video/webm" if suffix == ".webm" else "video/mp4",
                                  label="Original basketball shot preview", alternate=webm)
                    if is_sample:
                        st.download_button("Download sample video", video_bytes, "jumpshot-sample.mp4",
                                           "video/mp4", width="stretch", on_click="ignore")
            else:
                st.caption("This format can be analyzed, but browser preview may not be supported.")
        shooter_seed, target_ready = None, False
        if valid:
            if is_sample:
                st.caption("Sample practice footage supplied by Brandon Chyn. "
                           "Trimmed to one shot with the full body in view.")
            shooter_seed, target_ready = render_shooter_target(video_bytes, suffix, source, digest)
        video_timing = True
        if valid:
            with st.expander("Phase detection settings"):
                mode = st.radio("Phase timing", ["Video-aware (recommended)", "Original (strict)"],
                                key="js_phase_timing", horizontal=True,
                                help="Video-aware timing uses observable joint movement and shorter confirmation windows. Original retains the desktop detector's exact rules.")
                video_timing = mode == "Video-aware (recommended)"
        key_id = (digest, shooter_seed, video_timing) if valid and target_ready else None
        saved = st.session_state.get("analysis")
        if saved and saved[0] != key_id:
            # Only one video's result is held in this session.
            st.session_state.pop("analysis", None)
            saved = None
        analyze = st.button(
            "Analyze my shot" if not saved else "Analyze again",
            type="primary", width="stretch", disabled=not (valid and target_ready),
            key="js_analyze",
        )
        st.caption(
            "Video files are temporarily processed on the server. Temporary files are "
            "deleted after analysis; results remain in this app session."
        )
        if analyze and valid and target_ready:
            lock = resources()["analysis_slot"]
            if not lock.acquire(blocking=False):
                st.info("The analyzer is busy. Please try again shortly.")
            else:
                st.session_state.pop("analysis", None)
                bar = st.progress(0, text="Loading pose detector…")
                try:
                    result = measure(
                        video_bytes, suffix,
                        lambda value, text: bar.progress(value, text=text),
                        shooter_seed=shooter_seed, video_timing=video_timing,
                    )
                    result["coach"] = None
                    st.session_state["analysis"] = (key_id, result)
                    bar.progress(1.0, text="Analysis complete — your report is below.")
                except ValueError as exc:
                    bar.empty()
                    st.error(str(exc))
                except Exception:
                    bar.empty()
                    st.error("Analysis couldn’t finish. Try a shorter H.264 MP4.")
                    # Preserve diagnostic details in deployment logs without exposing them in the UI.
                    import logging
                    logging.getLogger(__name__).exception("Video analysis failed")
                finally:
                    lock.release()
        saved = st.session_state.get("analysis")
        return saved[1] if saved and saved[0] == key_id else None

def render_guide():
    with st.container(key="js_guide"):
        st.header("Get a clean read")
        st.markdown(
            "**Camera angle**\n\nFilm from the side with your entire body, including your feet and shooting hand, in frame.\n\n"
            "**Crowded footage**\n\nUse Shooter lock and mark the shooter's upper chest in the opening frame. Use Single person mode for solo clips.\n\n"
            "**One complete shot**\n\nInclude your setup, knee dip, release, and follow-through. Avoid cuts and slow motion.\n\n"
            "**Shooting hand**\n\nThe current detector is tuned for right-handed shots."
        )
        st.divider()
        st.markdown("**Supported video**")
        st.caption("MP4, MOV, AVI or WebM · Up to 25 MB · First 15 seconds. Live camera sessions up to 60 seconds.")
        st.markdown("**What you’ll receive**")
        st.write("Live tracking or annotated playback, measured joint angles, coaching feedback, and a CSV report.")

def render_results(result):
    st.divider()
    st.header("Shot analysis")
    source = result.get("source", "video")
    st.caption("Measurements from your webcam session." if source == "webcam" else "Measurements from your selected clip.")
    coverage = 100 * result["pose_frames"] / max(1, result["frames"])
    detected_phases = result.get("observed", set(result["measurements"]) | set(result["feedback"]))
    if source != "webcam":
        st.caption("Phase timing: " + ("Video-aware" if result.get("video_timing") else "Original (strict)"))
    with st.container(key="js_metrics"):
        a, b, c = st.columns(3)
        a.metric("Shooter tracked" if result.get("shooter_lock") else "Pose detected", f"{coverage:.0f}%",
                 help="Share of frames accepted by the shooter lock." if result.get("shooter_lock")
                 else "Share of analyzed frames that contain a detected person.")
        b.metric("Phases observed", f"{sum(phase in detected_phases for phase in PHASES)}/5",
                 help="Shot phases with reported measurements or feedback; this is not a form score.")
        c.metric("Completed sequences", str(result["shots"]),
                 help="Transitions into follow-through; not a count of made baskets.")
        duration = result.get("duration", result["frames"] / max(.001, result["fps"]))
        st.caption(f'{result["frames"]:,} frames analyzed · {duration:.1f} seconds')
    if result["limited"]:
        st.info("The live session reached its 60-second limit." if source == "webcam"
                else "Only the supported analysis window was processed (at most 15 seconds or 900 frames).")
    if result.get("shooter_lock") and result.get("skipped_frames"):
        st.info(f'{result["skipped_frames"]:,} frames skipped because a reliable shooter match was unavailable. '
                "Skipped frames do not contribute to angles or coaching.")
    if result.get("shooter_lock") and result.get("tracking_status", "").startswith(("Shooter lost", "Shooter not found")):
        st.warning("The tracker stopped accepting poses after losing the selected player. "
                   "Try a better starting marker or a clip with fewer obstructions.")
    if not result["pose_frames"]:
        st.warning("No pose was accepted. Adjust the starting marker or try a well-lit, full-body side-view clip.")
    elif not detected_phases:
        st.warning("Pose was detected, but no shot phases were identified. Include the complete shooting motion.")
    elif len(detected_phases.intersection(PHASES)) < len(PHASES):
        missing = [PHASE_LABELS[p] for p in PHASES if p not in detected_phases]
        st.warning("Incomplete phase sequence: " + ", ".join(missing)
                   + " not recognized. Feedback is based only on detected phases; "
                   "a stalled phase can include measurements from later motion.")
    if result.get("phase_trace"):
        with st.expander("Phase timing diagnostics"):
            st.caption("Frame-by-frame motion signals and detected phases. The CSV contains numerical data, not video.")
            st.download_button("Download phase trace (CSV)", phase_trace_csv(result["phase_trace"]),
                               "jumpshot-phase-trace.csv", "text/csv", on_click="ignore")

    # Put real, measured coaching before technical detail. Missing joints are
    # presented separately from feedback rather than treated as form mistakes.
    usable = [phase for phase in PHASES if phase in detected_phases
              and result["feedback"].get(phase)
              and (phase not in NEEDED or NEEDED[phase] in result["measurements"].get(phase, {}))]
    if usable:
        with st.container(border=True):
            st.subheader("Coaching feedback")
            for phase in usable:
                st.markdown(f"**{PHASE_LABELS[phase]}:** {result['feedback'][phase]}")
    gaps = [PHASE_LABELS[phase] for phase in PHASES if phase in detected_phases and phase in NEEDED
            and NEEDED[phase] not in result["measurements"].get(phase, {})]
    if gaps:
        st.warning("Some required joints were occluded or outside the frame during: "
                   + ", ".join(gaps) + ". Those mechanics cannot be assessed reliably from this recording.")

    playback, text_feedback = st.columns([3, 2], gap="large")
    with playback:
        with st.container(key="js_playback"):
            st.header("Tracked frame" if source == "webcam" else "Annotated playback")
            if result["video"]:
                show_playback(result["video"], frame=result["frame"],
                              poster_bgr=cv2.cvtColor(result["frame"], cv2.COLOR_RGB2BGR))
                st.download_button(
                    "Download annotated video", result["video"], "jumpshot-analysis.mp4",
                    "video/mp4", width="stretch", on_click="ignore",
                )
                with st.expander("View last tracked frame"):
                    st.image(result["frame"], caption="Last analyzed frame with pose overlay")
                st.caption("No audio is included in the annotated video.")
            else:
                st.image(result["frame"], caption="Last analyzed frame with pose overlay")
                if source == "webcam":
                    st.caption("Live camera sessions are not recorded; this is the last tracked frame.")
                else:
                    st.info("Video encoding was unavailable. You can still review the tracked frame and measured feedback.")
            st.caption("The phase breakdown provides a text version of the key measurements and feedback.")

    with text_feedback:
        with st.container(key="js_feedback"):
            st.header("Phase breakdown")
            for phase in PHASES:
                label = PHASE_LABELS[phase]
                data = result["measurements"].get(phase, {})
                message = result["feedback"].get(phase)
                with st.expander(label, expanded=phase in detected_phases):
                    if phase not in detected_phases:
                        st.caption("Not observed in this session.")
                    for metric, value in data.items():
                        st.markdown(f"**{metric_label(metric)}:** {metric_display(metric, value)}")
                        hits = result.get("metric_hits", {}).get(phase, {}).get(metric)
                        total = result.get("phase_frames", {}).get(phase)
                        if hits is not None and total:
                            st.caption(f"Measured in {hits} of {total} detected {label.lower()} frames.")
                    if message:
                        st.write(message)
            if detected_phases:
                st.download_button(
                    "Download measurement report (CSV)", report_csv(result),
                    "jumpshot-measurements.csv", "text/csv",
                    width="stretch", on_click="ignore",
                )
            st.caption("These are estimated 2D measurements, not a performance grade.")

    if result["measurements"]:
        with st.container(key="js_coach"):
            st.header("AI coaching")
            coaching_enabled = bool(os.getenv("GEMINI_API_KEY") and os.getenv("GEMINI_MODEL"))
            if coaching_enabled:
                st.caption("Optional: this sends the numerical phase measurements, not the video, to Gemini.")
                if st.button("Get AI coaching" if not result.get("coach") else "Refresh coaching",
                             key="js_generate_coach"):
                    with st.spinner("Preparing coaching feedback…"):
                        # Reuse the previously analyzed measurements, never rerun pose inference.
                        result["coach"] = ai_coach(result["measurements"])
                if result.get("coach"):
                    st.write(result["coach"])
            else:
                st.caption("AI coaching isn’t enabled for this deployment. The phase feedback above works without an API key.")

def render_app():
    inject_styles()
    with st.container(key="js_hero"):
        st.title("JumpShot AI")
        st.subheader("Understand your shooting mechanics.")
        st.write("Review your pose, joint angles, and feedback from setup to follow-through using computer vision.")
    st.markdown("## Analyze a shot")
    mode = st.radio("Analysis mode", ["Video upload / sample", "Live camera"],
                    horizontal=True, key="js_mode")
    left, right = st.columns([3, 2], gap="large")
    with left:
        if mode == "Live camera":
            result = render_live_input()
        else:
            live = st.session_state.get("js_live")
            if live is not None:
                live.leave_mode()
                # The old component is removed; a later visit starts a new camera session.
                st.session_state.pop("js_live", None)
                st.session_state.pop("js_live_report", None)
            result = render_input()
    with right:
        render_guide()
    if result is not None:
        render_results(result)
    st.divider()
    footer, link = st.columns([3, 1])
    footer.caption("JumpShot AI · Built by Brandon Chyn")
    link.link_button("View source", "https://github.com/beanchyn/jumpshot-ai",
                     width="stretch")

if __name__ == "__main__":
    render_app()
