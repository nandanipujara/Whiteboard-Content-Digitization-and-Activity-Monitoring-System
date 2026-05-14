import argparse
import sys
import os
import cv2
import numpy as np
from ultralytics import YOLO

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def calculate_teacher_score(bbox, frame_height):

    x1, y1, x2, y2 = bbox
    box_width = x2 - x1
    box_height = y2 - y1

    score = 0.0

   
    aspect_ratio = box_height / max(box_width, 1)
    if aspect_ratio > 1.3:
        score += 1.5

    
    area = box_width * box_height
    normalized_area = area / (frame_height * frame_height)
    score += normalized_area * 2

   
    score += 0.1

    return score


def find_teacher(scores, frame_counts):
    if not scores:
        return None

    # Average score = total score / frames seen (so new people aren't penalized)
    best_id = None
    best_avg = -1

    for track_id in scores:
        avg = scores[track_id] / max(frame_counts[track_id], 1)
        if avg > best_avg:
            best_avg = avg
            best_id = track_id

    return best_id




def draw_box(frame, bbox, label, color):
    
    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])

    # Draw the rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Draw a filled rectangle behind the label text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
    cv2.rectangle(frame, (x1, y1 - text_h - 10), (x1 + text_w + 8, y1), color, -1)

   
    cv2.putText(frame, label, (x1 + 4, y1 - 6), font, font_scale,
                (255, 255, 255), thickness)


def draw_info_panel(frame, head_count, teacher_count, student_count):
    
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    cv2.line(frame, (0, 50), (w, 50), (0, 200, 255), 2)

    # Write the counts
    text = (f"Head Count: {head_count}    "
            f"Teacher: {teacher_count}    "
            f"Students: {student_count}")
    cv2.putText(frame, text, (15, 33), font, 0.8, (255, 255, 255), 2)




def process_video(source, output="output.mp4", confidence=0.35, show=False):

    # ── Load the YOLO model ──
    print("[INFO] Loading YOLOv8 model...")
    model = YOLO("yolov8n.pt")  # 'n' = nano (fast & small)

    # ── Open the input video ──
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {source}")
        sys.exit(1)

    # Get video properties
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[INFO] Video: {frame_w}x{frame_h}, {fps:.0f} FPS, {total_frames} frames")

    # ── Setup output video writer ──
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output, fourcc, fps, (frame_w, frame_h))

    if not writer.isOpened():
        print("[ERROR] Cannot create output video file")
        sys.exit(1)

  
    scores = {}         
    frame_counts = {}   
    labels = {}         
    student_counter = 0 
    frame_number = 0

   
    TEACHER_COLOR = (0, 0, 255)   
    STUDENT_COLOR = (0, 255, 0)   

    # ── Process each frame ──
    print("[INFO] Processing video...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break  # end of video

        frame_number += 1

        
        results = model.track(
            source=frame,
            classes=[0],           
            conf=confidence,
            persist=True,           
            verbose=False,          
            tracker="bytetrack.yaml"
        )

       
        detections = []  

        if (results
                and results[0].boxes is not None
                and results[0].boxes.id is not None):

            boxes = results[0].boxes

            for box, tid in zip(boxes.xyxy, boxes.id):
                track_id = int(tid.item())
                bbox = box.cpu().numpy().tolist()  # [x1, y1, x2, y2]
                detections.append((track_id, bbox))

                # Update teacher score for this person
                s = calculate_teacher_score(bbox, frame_h)
                scores[track_id] = scores.get(track_id, 0) + s
                frame_counts[track_id] = frame_counts.get(track_id, 0) + 1

                # Assign a student label if we haven't seen this person before
                if track_id not in labels:
                    student_counter += 1
                    labels[track_id] = f"S{student_counter}"

        # ── Find the teacher (person with highest avg score) ──
        teacher_id = find_teacher(scores, frame_counts)

        # ── Draw boxes on the frame ──
        teacher_count = 0
        student_count = 0

        for track_id, bbox in detections:
            if track_id == teacher_id:
                # This person is the teacher
                label = f"T1 (ID:{track_id})"
                color = TEACHER_COLOR
                teacher_count = 1
            else:
                # This person is a student
                label = f"{labels[track_id]} (ID:{track_id})"
                color = STUDENT_COLOR
                student_count += 1

            draw_box(frame, bbox, label, color)

       
        head_count = len(detections)
        draw_info_panel(frame, head_count, teacher_count, student_count)

        
        writer.write(frame)

        if frame_number % 30 == 0 or frame_number == total_frames:
            pct = (frame_number / total_frames) * 100 if total_frames > 0 else 0
            print(f"\r  Frame {frame_number}/{total_frames} "
                  f"({pct:.1f}%) — People: {head_count}", end="")

        if show:
            preview = cv2.resize(frame, (min(frame_w, 1280), min(frame_h, 720)))
            cv2.imshow("Classroom Tracker", preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\n[INFO] Preview closed by user.")
                break

    cap.release()
    writer.release()
    if show:
        cv2.destroyAllWindows()

    print(f"\n\n{'='*50}")
    print(f"  Done! Output saved to: {output}")
    print(f"  Total unique people tracked: {len(labels)}")
    print(f"{'='*50}\n")




if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Classroom People Tracker using YOLOv8 + OpenCV"
    )
    parser.add_argument("--source", required=True,
                        help="Path to input classroom video (e.g. classroom.mp4)")
    parser.add_argument("--output", default="output.mp4",
                        help="Output video path (default: output.mp4)")
    parser.add_argument("--conf", type=float, default=0.35,
                        help="Detection confidence 0-1 (default: 0.35)")
    parser.add_argument("--show", action="store_true",
                        help="Show live preview while processing")

    args = parser.parse_args()

    # Check input file exists
    if not os.path.isfile(args.source):
        print(f"[ERROR] File not found: {args.source}")
        sys.exit(1)

    # Run the tracker
    process_video(
        source=args.source,
        output=args.output,
        confidence=args.conf,
        show=args.show,
    )
