"""
Multi-person + object detection with identity recognition -- fast, Raspberry Pi compatible.

Same features and arguments as multi_person_identify.py, but optimized:
  * Auto-exports YOLO to NCNN (much faster than PyTorch on Raspberry Pi CPUs).
  * Small InsightFace model (buffalo_sc) with a small detection size.
  * Camera capture runs in its own thread (always the freshest frame, no buffer lag).
  * Inference runs in a worker thread; the display loop never waits for it,
    so the preview stays smooth and boxes update as fast as the Pi allows.
  * Face recognition runs only every N inference cycles.
  * Optional --headless mode (no display) and Pi Camera Module support (--picamera).

Reference images (same as before)
    known_people/rahul.jpg, known_people/rahul_2.jpg, known_people/priya.png ...
  File name before the first underscore = person's name.

Install (64-bit Raspberry Pi OS recommended; Pi 4 / Pi 5)
    sudo apt install -y python3-opencv python3-picamera2     # picamera2 only for Pi Camera Module
    python3 -m venv --system-site-packages venv && source venv/bin/activate
    pip install ultralytics ncnn insightface onnxruntime
    (If numpy errors appear: pip install "numpy<2")

Run
    python multi_person_identify_pi.py                       # USB webcam
    python multi_person_identify_pi.py --picamera            # Pi Camera Module
    python multi_person_identify_pi.py --headless            # no monitor, prints names
    python multi_person_identify_pi.py --imgsz 256 --face-every 5   # even faster
    python multi_person_identify_pi.py --only-people

Tips for more FPS: lower --imgsz (320 -> 256), raise --face-every, use --width 640 --height 480,
use --only-people, and use a Pi 5 with active cooling.
Use only on people who have consented to being recognized.
Keys: q / ESC = quit.
"""
import argparse
import os
import platform
import threading
import time
import zlib
from collections import defaultdict

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from ultralytics import YOLO

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
IS_ARM = platform.machine().lower() in ("aarch64", "armv7l", "arm64")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--known", default="known_people", help="folder of reference images")
    p.add_argument("--source", default="0", help="camera index or video/stream URL")
    p.add_argument("--model", default="yolo11n.pt", help="YOLO weights (n is best for Pi)")
    p.add_argument("--conf", type=float, default=0.35, help="YOLO confidence")
    p.add_argument("--imgsz", type=int, default=320, help="YOLO inference size (256/320 for Pi)")
    p.add_argument("--max-det", type=int, default=300, help="max detections per frame")
    p.add_argument("--thresh", type=float, default=0.4,
                   help="face similarity threshold (higher = stricter, typical 0.35-0.5)")
    p.add_argument("--face-every", type=int, default=3,
                   help="run face recognition every N inference cycles (higher = faster)")
    p.add_argument("--face-size", type=int, default=320, help="face detector input size")
    p.add_argument("--face-model", default="buffalo_sc",
                   help="buffalo_sc (fastest) | buffalo_s | buffalo_l (most accurate, slow)")
    p.add_argument("--only-people", action="store_true", help="skip non-person objects")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--picamera", action="store_true", help="use Pi Camera Module via picamera2")
    p.add_argument("--headless", action="store_true", help="no display window; print results")
    p.add_argument("--no-ncnn", action="store_true", help="disable NCNN export (use PyTorch weights)")
    return p.parse_args()


# ----------------------------------------------------------------- camera
class Camera:
    """Threaded capture: always returns the most recent frame."""

    def __init__(self, args):
        self.use_pi = args.picamera
        self.frame = None
        self.lock = threading.Lock()
        self.running = True

        if self.use_pi:
            from picamera2 import Picamera2
            self.cam = Picamera2()
            cfg = self.cam.create_preview_configuration(
                main={"size": (args.width, args.height), "format": "RGB888"})
            self.cam.configure(cfg)
            self.cam.start()
        else:
            src = int(args.source) if args.source.isdigit() else args.source
            self.cap = cv2.VideoCapture(src)
            if isinstance(src, int):
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # faster USB cams
            if not self.cap.isOpened():
                raise RuntimeError(f"Could not open source: {args.source}")

        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            if self.use_pi:
                f = self.cam.capture_array()  # RGB888 -> already BGR-ordered for OpenCV
                ok = f is not None
            else:
                ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame = f

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.running = False
        self.thread.join(timeout=1)
        if self.use_pi:
            self.cam.stop()
        else:
            self.cap.release()


# ----------------------------------------------------------------- faces
def person_name_from_file(fname):
    base = os.path.splitext(fname)[0]
    return base.split("_")[0].strip() or base


def load_known(face_app, folder):
    known = defaultdict(list)
    if not os.path.isdir(folder):
        raise FileNotFoundError(
            f"Folder '{folder}' not found. Create it and add reference photos "
            f"(e.g. {folder}/rahul.jpg).")
    for fname in sorted(os.listdir(folder)):
        if not fname.lower().endswith(IMG_EXT):
            continue
        img = cv2.imread(os.path.join(folder, fname))
        if img is None:
            print(f"[skip] cannot read {fname}")
            continue
        # shrink huge photos so loading is quick on a Pi
        h, w = img.shape[:2]
        if max(h, w) > 1280:
            s = 1280 / max(h, w)
            img = cv2.resize(img, (int(w * s), int(h * s)))
        faces = face_app.get(img)
        if not faces:
            print(f"[skip] no face found in {fname}")
            continue
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        name = person_name_from_file(fname)
        known[name].append(face.normed_embedding)
        print(f"[ok]   {fname} -> {name}")
    if not known:
        raise RuntimeError("No usable reference faces loaded.")
    return {n: np.stack(e) for n, e in known.items()}


def best_identity(embedding, known, thresh):
    best_name, best_score = None, -1.0
    for name, embs in known.items():
        score = float(np.max(embs @ embedding))
        if score > best_score:
            best_name, best_score = name, score
    return (best_name, best_score) if best_score >= thresh else (None, best_score)


# ----------------------------------------------------------------- model
def load_yolo(model_path, imgsz, use_ncnn):
    """Load YOLO; on ARM auto-export to NCNN once (fast CPU inference)."""
    if use_ncnn and model_path.endswith(".pt"):
        ncnn_dir = os.path.splitext(model_path)[0] + "_ncnn_model"
        if not os.path.isdir(ncnn_dir):
            print(f"Exporting {model_path} to NCNN (one-time, may take a few minutes)...")
            YOLO(model_path).export(format="ncnn", imgsz=imgsz)
        return YOLO(ncnn_dir, task="detect"), True
    return YOLO(model_path), False


# ----------------------------------------------------------------- worker
class Inference:
    """Runs YOLO + face recognition in a background thread on the latest frame."""

    def __init__(self, args, yolo, face_app, known, is_ncnn):
        self.args, self.yolo, self.face_app, self.known = args, yolo, face_app, known
        self.is_ncnn = is_ncnn
        self.classes = [0] if args.only_people else None
        self.names = yolo.names
        self.dets = []          # list of (cls, conf, x1, y1, x2, y2)
        self.faces = []         # list of (cx, cy, name|None, score)
        self.infer_fps = 0.0
        self.lock = threading.Lock()
        self.frame = None
        self.running = True
        self.cycle = 0
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, frame):
        with self.lock:
            self.frame = frame

    def snapshot(self):
        with self.lock:
            return list(self.dets), list(self.faces), self.infer_fps

    def _loop(self):
        a = self.args
        prev = time.time()
        while self.running:
            with self.lock:
                frame, self.frame = self.frame, None
            if frame is None:
                time.sleep(0.003)
                continue
            self.cycle += 1

            kw = dict(classes=self.classes, conf=a.conf, imgsz=a.imgsz,
                      max_det=a.max_det, verbose=False)
            if not self.is_ncnn:
                kw["device"] = "cpu"
            res = self.yolo.predict(frame, **kw)[0]
            dets = [(int(b.cls[0]), float(b.conf[0]), *map(int, b.xyxy[0].tolist()))
                    for b in res.boxes]

            faces = None
            if self.cycle % a.face_every == 1 or a.face_every == 1:
                faces = []
                for f in self.face_app.get(frame):
                    x1, y1, x2, y2 = f.bbox
                    name, score = best_identity(f.normed_embedding, self.known, a.thresh)
                    faces.append(((x1 + x2) / 2, (y1 + y2) / 2, name, score))

            now = time.time()
            with self.lock:
                self.dets = dets
                if faces is not None:
                    self.faces = faces
                self.infer_fps = 0.8 * self.infer_fps + 0.2 * (1.0 / max(now - prev, 1e-6))
            prev = now

    def stop(self):
        self.running = False
        self.thread.join(timeout=2)


# ----------------------------------------------------------------- drawing
def color_for(name):
    h = zlib.crc32(name.encode()) % 180   # stable across runs
    b, g, r = cv2.cvtColor(np.uint8([[[h, 220, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
    return int(b), int(g), int(r)


def draw_label(img, text, x, y, color, scale=0.5):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    y = max(y, th + 6)
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)


def annotate(frame, dets, faces, names, only_people):
    people, objects, recognized = 0, defaultdict(int), set()
    for cls, conf, x1, y1, x2, y2 in dets:
        if cls == 0:
            people += 1
            named = [(n, s) for (cx, cy, n, s) in faces
                     if n is not None and x1 <= cx <= x2 and y1 <= cy <= y2]
            if named:
                name, score = max(named, key=lambda t: t[1])
                recognized.add(name)
                color, label, thick = color_for(name), f"{name} {score:.2f}", 3
            else:
                color, label, thick = (0, 255, 0), f"unknown person {conf:.2f}", 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            draw_label(frame, label, x1, y1, color)
        elif not only_people:
            objects[names[cls]] += 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 160, 0), 2)
            draw_label(frame, f"{names[cls]} {conf:.2f}", x1, y1, (255, 160, 0), 0.45)
    return people, objects, recognized


# ----------------------------------------------------------------- main
def main():
    args = parse_args()
    print(f"Platform: {platform.machine()}  (ARM={IS_ARM})")

    use_ncnn = (IS_ARM and not args.no_ncnn)
    yolo, is_ncnn = load_yolo(args.model, args.imgsz, use_ncnn)
    print(f"YOLO backend: {'NCNN' if is_ncnn else 'PyTorch (CPU)'}")

    face_app = FaceAnalysis(name=args.face_model,
                            providers=["CPUExecutionProvider"],
                            allowed_modules=["detection", "recognition"])
    face_app.prepare(ctx_id=-1, det_size=(640, 640))       # larger size for reference photos
    known = load_known(face_app, args.known)
    face_app.prepare(ctx_id=-1, det_size=(args.face_size, args.face_size))  # fast size for live use
    print(f"Loaded {len(known)} known people: {', '.join(known)}")

    cam = Camera(args)
    infer = Inference(args, yolo, face_app, known, is_ncnn)

    prev, fps, last_print = time.time(), 0.0, 0.0
    try:
        while True:
            frame = cam.read()
            if frame is None:
                time.sleep(0.005)
                continue
            infer.submit(frame.copy())               # worker grabs the latest one when free
            dets, faces, infer_fps = infer.snapshot()

            people, objects, recognized = annotate(frame, dets, faces, yolo.names, args.only_people)

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
            prev = now

            if args.headless:
                if now - last_print > 1.0:
                    last_print = now
                    print(f"people={people} identified={sorted(recognized) or '-'} "
                          f"objects={dict(objects) or '-'} detect_fps={infer_fps:.1f}")
                time.sleep(0.01)
                continue

            hud = f"People: {people} | Identified: {len(recognized)} | View {fps:.0f} FPS | Detect {infer_fps:.1f} FPS"
            cv2.putText(frame, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2, cv2.LINE_AA)
            if recognized:
                cv2.putText(frame, "Found: " + ", ".join(sorted(recognized)), (8, 46),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
            if objects and not args.only_people:
                summary = ", ".join(f"{k} x{v}" for k, v in sorted(objects.items()))
                cv2.putText(frame, "Objects: " + summary, (8, 68),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 160, 0), 1, cv2.LINE_AA)

            cv2.imshow("Multi-Person Identify (Pi)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        infer.stop()
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
