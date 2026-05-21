"""
Classroom People Tracker — YOLOv8 + OpenCV

Detects people in a classroom video, tracks them with unique IDs,
figures out who the teacher is vs students, and overlays a head count.

Usage:
    python classroom_tracker.py --source classroom.mp4
    python classroom_tracker.py --source classroom.mp4 --show
"""

import argparse
import sys
import os
import cv2
import numpy as np
from ultralytics import YOLO

# Prevents OpenMP crash on Windows when using Anaconda + PyTorch together
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# --------------- Teacher Detection Logic ---------------
# The idea: teacher STANDS so their bounding box is tall (high aspect ratio)
# and they appear larger in frame. We score each person every frame,
# then whoever has the highest avg score across all frames = teacher.

def calculate_teacher_score(bbox, frame_height):
    """Returns a score for how likely this person is the teacher."""
    x1, y1, x2, y2 = bbox
    box_width = x2 - x1
    box_height = y2 - y1
    score = 0.0

    # Standing person = tall box, aspect ratio > 1.3 (height >> width)
    aspect_ratio = box_height / max(box_width, 1)
    if aspect_ratio > 1.3:
        score += 1.5

    # Bigger bounding box = closer to camera / standing up
    area = box_width * box_height
    normalized_area = area / (frame_height * frame_height)
    score += normalized_area * 2

    # Small bonus for just being visible (rewards consistent presence)
    score += 0.1

    return score


def find_teacher(scores, frame_counts):
    """Returns the track_id with the highest average score = teacher."""
    if not scores:
        return None

    best_id = None
    best_avg = -1
    for track_id in scores:
        # Avg score avoids bias — a person seen for 5 frames shouldn't
        # beat someone seen for 100 frames just because of accumulation
        avg = scores[track_id] / max(frame_counts[track_id], 1)
        if avg > best_avg:
            best_avg = avg
            best_id = track_id

    return best_id


# --------------- Drawing Functions ---------------

def draw_box(frame, bbox, label, color):
    """Draws a bounding box with a label tag on the frame."""
    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])

    # Bounding box rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Filled background behind label so text is readable
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), _ = cv2.getTextSize(label, font, 0.6, 2)
    cv2.rectangle(frame, (x1, y1 - text_h - 10), (x1 + text_w + 8, y1), color, -1)

    # White label text
    cv2.putText(frame, label, (x1 + 4, y1 - 6), font, 0.6, (255, 255, 255), 2)


def draw_info_panel(frame, head_count, teacher_count, student_count):
    """Draws the dark bar at the top showing head count, teacher, students."""
    h, w = frame.shape[:2]

    # Semi-transparent dark overlay (blend original + dark rectangle)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Orange accent line under the bar
    cv2.line(frame, (0, 50), (w, 50), (0, 200, 255), 2)

    # Display counts
    text = (f"Head Count: {head_count}    "
            f"Teacher: {teacher_count}    "
            f"Students: {student_count}")
    cv2.putText(frame, text, (15, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


# --------------- Main Processing ---------------

def process_video(source, output="output.mp4", confidence=0.35, show=False):
    """Reads a video, detects+tracks people, labels teacher/students, saves output."""

    # Load YOLOv8 nano model (smallest & fastest version)
    print("[INFO] Loading YOLOv8 model...")
    model = YOLO("yolov8n.pt")

    # Open input video
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {source}")
        sys.exit(1)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[INFO] Video: {frame_w}x{frame_h}, {fps:.0f} FPS, {total_frames} frames")

    # Setup output video writer (mp4v codec for .mp4 files)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output, fourcc, fps, (frame_w, frame_h))
    if not writer.isOpened():
        print("[ERROR] Cannot create output video file")
        sys.exit(1)

    # Tracking state — these dicts use track_id as key
    scores = {}         # cumulative teacher score per person
    frame_counts = {}   # how many frames each person has been seen
    labels = {}         # display label per person ("S1", "S2", etc.)
    student_counter = 0
    frame_number = 0

    TEACHER_COLOR = (0, 0, 255)   # Red (BGR)
    STUDENT_COLOR = (0, 255, 0)   # Green (BGR)

    print("[INFO] Processing video...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_number += 1

        # YOLO detect + track: classes=[0] = only "person" (COCO class 0)
        # persist=True keeps the same ID for the same person across frames
        # bytetrack.yaml = ByteTrack algorithm (built into ultralytics)
        results = model.track(
            source=frame,
            classes=[0],
            conf=confidence,
            persist=True,
            verbose=False,
            tracker="bytetrack.yaml"
        )

        # Extract detections — each detection = (track_id, bounding_box)
        detections = []

        if (results
                and results[0].boxes is not None
                and results[0].boxes.id is not None):

            boxes = results[0].boxes
            for box, tid in zip(boxes.xyxy, boxes.id):
                track_id = int(tid.item())
                bbox = box.cpu().numpy().tolist()   # [x1, y1, x2, y2]
                detections.append((track_id, bbox))

                # Accumulate teacher score for this person
                s = calculate_teacher_score(bbox, frame_h)
                scores[track_id] = scores.get(track_id, 0) + s
                frame_counts[track_id] = frame_counts.get(track_id, 0) + 1

                # First time seeing this person → give them a student label
                if track_id not in labels:
                    student_counter += 1
                    labels[track_id] = f"S{student_counter}"

        # Decide who is the teacher based on accumulated scores
        teacher_id = find_teacher(scores, frame_counts)

        # Draw bounding boxes — red for teacher, green for students
        teacher_count = 0
        student_count = 0

        for track_id, bbox in detections:
            if track_id == teacher_id:
                label = f"T1 (ID:{track_id})"
                color = TEACHER_COLOR
                teacher_count = 1
            else:
                label = f"{labels[track_id]} (ID:{track_id})"
                color = STUDENT_COLOR
                student_count += 1

            draw_box(frame, bbox, label, color)

        # Draw info panel and write frame to output
        head_count = len(detections)
        draw_info_panel(frame, head_count, teacher_count, student_count)
        writer.write(frame)

        # Progress log every 30 frames
        if frame_number % 30 == 0 or frame_number == total_frames:
            pct = (frame_number / total_frames) * 100 if total_frames > 0 else 0
            print(f"\r  Frame {frame_number}/{total_frames} "
                  f"({pct:.1f}%) — People: {head_count}", end="")

        # Optional live preview window (press 'q' to quit)
        if show:
            preview = cv2.resize(frame, (min(frame_w, 1280), min(frame_h, 720)))
            cv2.imshow("Classroom Tracker", preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\n[INFO] Preview closed by user.")
                break

    # Cleanup
    cap.release()
    writer.release()
    if show:
        cv2.destroyAllWindows()

    print(f"\n\n{'='*50}")
    print(f"  Done! Output saved to: {output}")
    print(f"  Total unique people tracked: {len(labels)}")
    print(f"{'='*50}\n")


# --------------- Entry Point ---------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Classroom People Tracker using YOLOv8 + OpenCV"
    )
    parser.add_argument("--source", required=True,
                        help="Path to input classroom video")
    parser.add_argument("--output", default="output.mp4",
                        help="Output video path (default: output.mp4)")
    parser.add_argument("--conf", type=float, default=0.35,
                        help="Detection confidence 0-1 (default: 0.35)")
    parser.add_argument("--show", action="store_true",
                        help="Show live preview while processing")

    args = parser.parse_args()

    if not os.path.isfile(args.source):
        print(f"[ERROR] File not found: {args.source}")
        sys.exit(1)

    process_video(
        source=args.source,
        output=args.output,
        confidence=args.conf,
        show=args.show,
    )
