"""
Real-time human (person) detection from a camera using PyTorch + Ultralytics YOLO.

Install:
    pip install ultralytics opencv-python

Run:
    python human_detect.py                  # default webcam (index 0)
    python human_detect.py --source 1       # another camera
    python human_detect.py --source rtsp://user:pass@ip/stream
    python human_detect.py --model yolo11s.pt --conf 0.5

Press 'q' or ESC in the window to quit.
"""
import argparse
import time

import cv2
import torch
from ultralytics import YOLO

PERSON_CLASS_ID = 0  # COCO class 0 = person


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="camera index or video/stream URL")
    p.add_argument("--model", default="yolo11n.pt", help="YOLO weights (n=fastest, s/m/l/x=more accurate)")
    p.add_argument("--conf", type=float, default=0.4, help="confidence threshold")
    p.add_argument("--imgsz", type=int, default=640, help="inference image size")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    return p.parse_args()


def main():
    args = parse_args()

    # Pick best available device: CUDA GPU > Apple MPS > CPU
    if torch.cuda.is_available():
        device = "cuda:0"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    model = YOLO(args.model)  # weights auto-download on first run

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera/source: {args.source}")

    prev = time.time()
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("No frame received, exiting.")
            break

        # classes=[0] -> only detect people
        results = model.predict(
            frame,
            classes=[PERSON_CLASS_ID],
            conf=args.conf,
            imgsz=args.imgsz,
            device=device,
            verbose=False,
        )[0]

        count = 0
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            score = float(box.conf[0])
            count += 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"person {score:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), (0, 255, 0), -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

        # FPS (smoothed)
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
        prev = now
        cv2.putText(frame, f"People: {count}  FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2, cv2.LINE_AA)

        cv2.imshow("Human Detection (YOLO)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
