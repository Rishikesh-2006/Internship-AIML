"""
Multi-person + object detection with identity recognition -- NO torch, NO ultralytics.

Runs the YOLO model you exported on your PC (yolo11n.onnx) with onnxruntime only,
plus InsightFace for recognizing known people. Same arguments as the other scripts.

Packages needed on the device:
    pip install --no-cache-dir opencv-python numpy onnxruntime insightface
    (opencv-python-headless if you only use --headless; picamera2 only for Pi Camera Module)

Files needed on the device:
    multi_person_identify_onnx.py
    yolo11n.onnx                       (from export_onnx.py on your PC)
    known_people/                      (reference photos: rahul.jpg, rahul_2.jpg, priya.png ...)
    ~/.insightface/models/buffalo_sc/  (optional: copy from your PC to avoid a download)

Run:
    python multi_person_identify_onnx.py
    python multi_person_identify_onnx.py --picamera
    python multi_person_identify_onnx.py --headless
    python multi_person_identify_onnx.py --only-people --face-every 5

Use only on people who have consented to being recognized.
Keys: q / ESC = quit.
"""
import argparse
import os
import threading
import time
import zlib
from collections import defaultdict

import cv2
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
        "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
        "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
        "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
        "toothbrush"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--known", default="known_people", help="folder of reference images")
    p.add_argument("--source", default="0", help="camera index or video/stream URL")
    p.add_argument("--model", default="yolo11n.onnx", help="ONNX model exported on your PC")
    p.add_argument("--conf", type=float, default=0.35, help="detection confidence")
    p.add_argument("--imgsz", type=int, default=320,
                   help="only used if the ONNX model has a dynamic size; otherwise taken from the model")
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
    return p.parse_args()


# ----------------------------------------------------------------- YOLO via onnxruntime
class OnnxYolo:
    def __init__(self, path, imgsz, conf, max_det, only_people, nms_iou=0.45):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"ONNX model not found: {path} (run export_onnx.py on your PC)")
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count() or 4
        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.sess = ort.InferenceSession(path, so, providers=providers)
        print(f"YOLO (onnxruntime) providers: {self.sess.get_providers()}")
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        h, w = inp.shape[2], inp.shape[3]
        self.h, self.w = (h, w) if isinstance(h, int) and isinstance(w, int) else (imgsz, imgsz)
        self.conf, self.max_det, self.only_people, self.nms_iou = conf, max_det, only_people, nms_iou

    def detect(self, frame):
        """Returns list of (cls, conf, x1, y1, x2, y2) in original-frame pixels."""
        h0, w0 = frame.shape[:2]
        r = min(self.w / w0, self.h / h0)
        nw, nh = int(round(w0 * r)), int(round(h0 * r))
        padx, pady = (self.w - nw) // 2, (self.h - nh) // 2
        canvas = np.full((self.h, self.w, 3), 114, np.uint8)
        canvas[pady:pady + nh, padx:padx + nw] = cv2.resize(frame, (nw, nh))
        blob = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)[None] / 255.0

        out = np.squeeze(self.sess.run(None, {self.input_name: blob})[0])
        if out.shape[0] < out.shape[1]:        # (4+nc, N) -> (N, 4+nc)
            out = out.T
        boxes, scores = out[:, :4], out[:, 4:]
        if self.only_people:
            cls = np.zeros(len(scores), dtype=int)
            conf = scores[:, 0]
        else:
            cls = scores.argmax(1)
            conf = scores[np.arange(len(scores)), cls]

        keep = conf >= self.conf
        if not keep.any():
            return []
        boxes, cls, conf = boxes[keep], cls[keep], conf[keep]

        cx, cy, bw, bh = boxes.T
        x1 = np.clip((cx - bw / 2 - padx) / r, 0, w0 - 1)
        y1 = np.clip((cy - bh / 2 - pady) / r, 0, h0 - 1)
        x2 = np.clip((cx + bw / 2 - padx) / r, 0, w0 - 1)
        y2 = np.clip((cy + bh / 2 - pady) / r, 0, h0 - 1)

        # class-aware NMS: shift boxes of different classes apart
        off = cls * 4096.0
        nms_boxes = np.stack([x1 + off, y1, x2 - x1, y2 - y1], 1).tolist()
        idx = cv2.dnn.NMSBoxes(nms_boxes, conf.tolist(), self.conf, self.nms_iou)
        idx = np.array(idx).flatten()[: self.max_det]
        return [(int(cls[i]), float(conf[i]), int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i])) for i in idx]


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
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            if not self.cap.isOpened():
                raise RuntimeError(f"Could not open source: {args.source}")

        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            if self.use_pi:
                f = self.cam.capture_array()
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


# ----------------------------------------------------------------- worker
class Inference:
    """Runs detection + face recognition in a background thread on the latest frame."""

    def __init__(self, args, detector, face_app, known):
        self.args, self.detector, self.face_app, self.known = args, detector, face_app, known
        self.dets, self.faces = [], []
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

            dets = self.detector.detect(frame)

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
    h = zlib.crc32(name.encode()) % 180
    b, g, r = cv2.cvtColor(np.uint8([[[h, 220, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
    return int(b), int(g), int(r)


def draw_label(img, text, x, y, color, scale=0.5):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    y = max(y, th + 6)
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)


def annotate(frame, dets, faces, only_people):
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
            objects[COCO[cls]] += 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 160, 0), 2)
            draw_label(frame, f"{COCO[cls]} {conf:.2f}", x1, y1, (255, 160, 0), 0.45)
    return people, objects, recognized


# ----------------------------------------------------------------- main
def main():
    args = parse_args()

    detector = OnnxYolo(args.model, args.imgsz, args.conf, args.max_det, args.only_people)

    face_app = FaceAnalysis(name=args.face_model, providers=["CPUExecutionProvider"],
                            allowed_modules=["detection", "recognition"])
    face_app.prepare(ctx_id=-1, det_size=(640, 640))       # larger size for reference photos
    known = load_known(face_app, args.known)
    face_app.prepare(ctx_id=-1, det_size=(args.face_size, args.face_size))  # fast size for live use
    print(f"Loaded {len(known)} known people: {', '.join(known)}")

    cam = Camera(args)
    infer = Inference(args, detector, face_app, known)

    prev, fps, last_print = time.time(), 0.0, 0.0
    try:
        while True:
            frame = cam.read()
            if frame is None:
                time.sleep(0.005)
                continue
            infer.submit(frame.copy())
            dets, faces, infer_fps = infer.snapshot()
            people, objects, recognized = annotate(frame, dets, faces, args.only_people)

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

            cv2.imshow("Multi-Person Identify (ONNX)", frame)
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
