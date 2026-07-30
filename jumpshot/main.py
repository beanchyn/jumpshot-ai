# main.py
import sys
import os
import cv2
from pose.landmarker     import download_model, create_landmarker, detect
from pose.angles         import analyze_frame
from shot.phase_detector import ShotPhaseDetector
from shot.feedback       import generate_feedback
from shot.llm_feedback   import get_llm_feedback
from shot.history        import save_session, get_improvement_summary
from display.overlay     import (draw_landmarks, draw_angle_label,
                                  draw_phase_banner, draw_feedback,
                                  collect_feedback_summary)

def get_source():
    """Ask the user in the terminal whether they want webcam or video file."""
    print("\n=============================")
    print("   JumpShot AI")
    print("=============================")
    print("1. Live webcam")
    print("2. Video file")
    print("=============================")

    while True:
        choice = input("Select mode (1 or 2): ").strip()
        if choice == "1":
            return 0
        elif choice == "2":
            path = input("Enter video file path: ").strip()
            path = path.strip('"').strip("'")
            if not os.path.exists(path):
                print(f"  File not found: {path}\n")
                continue
            return path
        else:
            print("  Invalid choice — enter 1 or 2\n")


def run(source):
    download_model()
    landmarker   = create_landmarker()
    detector     = ShotPhaseDetector()
    feedback_log = []

    # tracks the best (most representative) angles seen per phase this session
    # used for LLM feedback and history saving
    session_phase_data = {}
    last_phase         = "idle"

    # show improvement from last session at startup
    improvement = get_improvement_summary()
    if improvement:
        print("\n=== IMPROVEMENT SINCE LAST SESSION ===")
        print(improvement)
        print("======================================\n")

    is_video = source != 0
    cap      = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: could not open source '{source}'")
        return

    fps    = cap.get(cv2.CAP_PROP_FPS) or 30
    delay  = int(1000 / fps)
    paused = False

    print(f"\nRunning — press Q to quit\n")

    # holds the latest LLM feedback string to display on screen
    llm_feedback_text = None

    while cap.isOpened():
        if not paused:
            ret, frame = cap.read()
            if not ret:
                if is_video:
                    print("Video ended — press Q to quit")
                    cv2.waitKey(0)
                break

            h, w, _ = frame.shape
            result   = detect(landmarker, frame)

            if result.pose_landmarks:
                for pose_landmarks in result.pose_landmarks:
                    draw_landmarks(frame, pose_landmarks, w, h)

                    phase  = detector.update(pose_landmarks, w, h)
                    angles = analyze_frame(pose_landmarks, w, h)

                    if "elbow_angle" in angles and "elbow_pos" in angles:
                        draw_angle_label(frame, angles["elbow_angle"], angles["elbow_pos"])
                    if "knee_angle" in angles and "knee_pos" in angles:
                        draw_angle_label(frame, angles["knee_angle"], angles["knee_pos"])

                    draw_phase_banner(frame, phase)

                    fb = generate_feedback(angles, phase)
                    draw_feedback(frame, fb)
                    for text, _ in fb:
                        feedback_log.append((phase, text))

                    # collect angles per phase for history + LLM
                    # store the angles once per phase transition
                    if phase != "idle" and angles:
                        clean = {k: v for k, v in angles.items()
                                 if isinstance(v, float) and "pos" not in k}
                        if clean:
                            # average into the session data for this phase
                            if phase not in session_phase_data:
                                session_phase_data[phase] = clean
                            else:
                                for metric, val in clean.items():
                                    if metric in session_phase_data[phase]:
                                        # running average
                                        session_phase_data[phase][metric] = round(
                                            (session_phase_data[phase][metric] + val) / 2, 1
                                        )
                                    else:
                                        session_phase_data[phase][metric] = val

                    # when a full shot is complete (we hit follow_through)
                    # call Claude for coaching feedback
                    if phase == "follow_through" and last_phase != "follow_through":
                        print("\nShot complete — getting AI coaching feedback...")
                        llm_feedback_text = get_llm_feedback(session_phase_data)
                        if llm_feedback_text:
                            print(f"\nCoach: {llm_feedback_text}\n")

                    last_phase = phase

                    # draw LLM feedback on screen if we have it
                    if llm_feedback_text:
                        # wrap text across multiple lines since it's long
                        words     = llm_feedback_text.split()
                        lines     = []
                        line      = ""
                        for word in words:
                            if len(line + word) < 55:
                                line += word + " "
                            else:
                                lines.append(line.strip())
                                line = word + " "
                        lines.append(line.strip())

                        # dark background box
                        box_h = 30 + len(lines) * 28
                        cv2.rectangle(frame, (0, h - box_h - 10),
                                      (w, h), (0, 0, 0), -1)
                        cv2.putText(frame, "AI Coach:", (10, h - box_h + 15),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                    (50, 200, 255), 1)
                        for i, line in enumerate(lines):
                            cv2.putText(frame, line,
                                        (10, h - box_h + 40 + i * 28),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                        (255, 255, 255), 2)

            if is_video:
                cv2.putText(frame, "SPACE: pause  Q: quit",
                            (w - 260, h - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

            cv2.imshow("JumpShot AI", frame)
            last_frame = frame

        key = cv2.waitKey(delay if not paused else 50) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' ') and is_video:
            paused = not paused
            if paused:
                cv2.putText(last_frame, "PAUSED", (w // 2 - 60, h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
                cv2.imshow("JumpShot AI", last_frame)

    cap.release()
    cv2.destroyAllWindows()

    # save session and print summary
    if session_phase_data:
        print("\nSaving session...")
        final_feedback = get_llm_feedback(session_phase_data)
        if final_feedback:
            print(f"\nFinal Coach Feedback: {final_feedback}")
        save_session(session_phase_data, final_feedback)

    if feedback_log:
        from display.overlay import collect_feedback_summary
        summary = collect_feedback_summary(feedback_log)
        print("\n=== SESSION SUMMARY ===")
        for phase, message in summary.items():
            print(f"  {phase.upper():15} -> {message}")

    print("\nSession ended.")


if __name__ == "__main__":
    source = get_source()
    run(source)