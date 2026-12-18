"""
YOLOv8 Face Mask Detector wrapper for the CSC 126 Final Project Flask app.

Extends the midterm OpenCV pipeline (`maskcore.py` + `facekit.py`) with a
trained YOLOv8 object detection model (`best.pt`).

Place your trained weight file at `models/best.pt`, or set the environment
variable `YOLO_WEIGHTS=/path/to/best.pt`.
"""
import os
import time
from pathlib import Path

import numpy as np

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "models" / "best.pt"
CONF_THRESHOLD = float(os.environ.get("YOLO_CONF", "0.35"))
IOU_THRESHOLD = float(os.environ.get("YOLO_IOU", "0.45"))
IMGSZ = int(os.environ.get("YOLO_IMGSZ", "640"))


def map_class_to_status(class_name: str) -> str:
    """
    Normalize common face-mask dataset labels into the compliance statuses
    used by the web interface.
    """
    name = class_name.strip().lower().replace("-", "_").replace(" ", "_")

    # Improperly worn mask variants
    if any(k in name for k in ("incorrect", "improper", "below_nose", "under_nose", "chin", "wrong")):
        return "MASK BELOW NOSE" if "nose" in name else ("MASK ON CHIN" if "chin" in name else "CHECK MASK")

    # No mask variants
    if any(k in name for k in ("without_mask", "no_mask", "nomask", "unmasked", "bare")):
        return "NO MASK"

    # Properly worn mask variants
    if any(k in name for k in ("with_mask", "mask_on", "proper", "masked", "good")):
        return "MASK ON"
    if name == "mask":
        return "MASK ON"

    return "CHECK MASK"


class YoloMaskDetector:
    """Thin wrapper around Ultralytics YOLO for frame/image inference."""

    def __init__(self, weights_path=None, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, imgsz=IMGSZ):
        self.weights_path = Path(weights_path or os.environ.get("YOLO_WEIGHTS", DEFAULT_WEIGHTS))
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.model = None
        self.names = {}
        self.error = None
        self._load()

    def _load(self):
        if not self.weights_path.exists():
            self.error = (
                f"Trained weights not found at '{self.weights_path}'. "
                "Train with train_and_infer_yolov8.py and copy best.pt to models/best.pt."
            )
            return
        try:
            from ultralytics import YOLO
        except ImportError:
            self.error = (
                "The 'ultralytics' package is not installed. "
                "Run: pip install ultralytics"
            )
            return
        try:
            self.model = YOLO(str(self.weights_path))
            self.names = {int(k): str(v) for k, v in self.model.names.items()}
            self.error = None
        except Exception as exc:
            self.model = None
            self.error = f"Failed to load YOLOv8 weights: {exc}"

    @property
    def ready(self) -> bool:
        return self.model is not None

    def info(self) -> dict:
        return {
            "ready": self.ready,
            "weights": str(self.weights_path.name) if self.weights_path else "",
            "weights_exists": self.weights_path.exists(),
            "classes": self.names,
            "conf": self.conf,
            "imgsz": self.imgsz,
            "error": self.error,
        }

    def detect(self, frame_bgr: np.ndarray, max_faces: int = 10):
        """
        Run YOLOv8 inference on a BGR OpenCV image.

        Returns:
            boxes (list[dict]): Each dict has id, status, raw_class, confidence, box [x, y, w, h]
            stable (list[dict]): Same people list formatted for summarise()
            infer_ms (float): Inference time in milliseconds
        """
        if not self.ready:
            raise RuntimeError(self.error or "YOLOv8 model is not loaded.")

        t0 = time.perf_counter()
        results = self.model.predict(
            source=frame_bgr,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        res = results[0]
        speed = getattr(res, "speed", None) or {}
        infer_ms = float(speed.get("inference", elapsed_ms))

        detections = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)

            order = np.argsort(-confs)[:max_faces]
            H, W = frame_bgr.shape[:2]
            for idx, k in enumerate(order, start=1):
                x1, y1, x2, y2 = xyxy[k]
                x = max(0, int(round(x1)))
                y = max(0, int(round(y1)))
                w = max(1, min(W - x, int(round(x2 - x1))))
                h = max(1, min(H - y, int(round(y2 - y1))))
                raw_cls = self.names.get(int(clss[k]), f"class_{clss[k]}")
                status = map_class_to_status(raw_cls)
                conf = float(confs[k])
                detections.append({
                    "id": idx,
                    "status": status,
                    "raw_class": raw_cls,
                    "confidence": round(conf, 3),
                    "box": [x, y, w, h],
                })

        stable = [
            {
                "id": d["id"],
                "status": d["status"],
                "raw_class": d["raw_class"],
                "confidence": d["confidence"],
            }
            for d in detections
        ]
        return detections, stable, round(infer_ms, 1)
