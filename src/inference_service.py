"""Inference service for the Fracture Detection & Explanation module.

Single place that turns an uploaded radiograph into findings. It guarantees:

* **Train/inference parity (H1, H6):** the detector sees exactly the
  preprocessing it was trained on (CLAHE, optional Gaussian blur, square
  resize to the training size), as recorded in the deployment record.
* **Correct geometry (H1):** boxes predicted on the square model input are
  mapped back to the coordinates of the image shown to the user.
* **No disk writes (H7):** inference runs on in-memory arrays; the uploaded
  image is never written to a temporary file.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from src.preprocessing import apply_clahe_gray

# Fallback when runs/deployment.json is missing (baseline train-23 recipe).
DEFAULT_DETECTOR_RECORD: dict[str, Any] = {
    "name": "train-23 (baseline, belum dikalibrasi)",
    "weights": "runs/detect/train-23/weights/best.pt",
    "imgsz": 640,
    "preprocessing": {"use_clahe": True, "clahe_clip_limit": 2.0, "clahe_tile_grid_size": [8, 8], "gaussian_kernel": 5},
    "operating_threshold": 0.25,
    "threshold_source": "default Ultralytics (tidak dikalibrasi pada FROC validasi)",
}


@dataclass
class Finding:
    finding_id: str
    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def center_rel(self, image_w: int, image_h: int) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2 / max(1, image_w), (self.y1 + self.y2) / 2 / max(1, image_h)

    def as_row(self, image_w: int, image_h: int) -> dict[str, Any]:
        cx = (self.x1 + self.x2) / 2 / max(1, image_w)
        cy = (self.y1 + self.y2) / 2 / max(1, image_h)
        return {
            "ID": self.finding_id,
            "Skor": round(self.score, 3),
            "Pusat (x, y)": f"{cx:.0%}, {cy:.0%}",
            "Ukuran (px)": f"{self.width:.0f} × {self.height:.0f}",
        }


@dataclass
class DetectionOutput:
    findings: list[Finding]
    below_threshold: list[Finding] = field(default_factory=list)
    threshold: float = 0.25

    @property
    def boxes_xyxy(self) -> np.ndarray:
        return np.array([[f.x1, f.y1, f.x2, f.y2] for f in self.findings], dtype=np.float64).reshape(-1, 4)


def preprocess_for_detector(rgb: np.ndarray, prep: dict[str, Any], imgsz: int) -> np.ndarray:
    """Replicate src/preprocessing.process_image on an in-memory RGB image.

    Returns a square (imgsz x imgsz) 3-channel BGR uint8 image.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    if prep.get("use_clahe", True):
        gray = apply_clahe_gray(
            gray,
            clip_limit=float(prep.get("clahe_clip_limit", 2.0)),
            tile_grid_size=tuple(prep.get("clahe_tile_grid_size", (8, 8))),
        )
    k = int(prep.get("gaussian_kernel", 0))
    if k > 1:
        k = k if k % 2 == 1 else k + 1
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    gray = cv2.resize(gray, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def scale_boxes_to_image(boxes_xyxy: np.ndarray, imgsz: int, image_w: int, image_h: int) -> np.ndarray:
    """Map boxes from the square model input back to original image pixels."""
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4).copy()
    boxes[:, [0, 2]] *= image_w / float(imgsz)
    boxes[:, [1, 3]] *= image_h / float(imgsz)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, image_w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, image_h)
    return boxes


def build_findings(
    boxes_xyxy: np.ndarray, scores: Sequence[float], threshold: float
) -> tuple[list[Finding], list[Finding]]:
    order = np.argsort(-np.asarray(scores, dtype=np.float64))
    above, below = [], []
    for rank, i in enumerate(order, start=1):
        x1, y1, x2, y2 = (float(v) for v in boxes_xyxy[i])
        f = Finding(f"T{rank}", x1, y1, x2, y2, float(scores[i]))
        (above if f.score >= threshold else below).append(f)
    for n, f in enumerate(above, start=1):
        f.finding_id = f"T{n}"
    for n, f in enumerate(below, start=1):
        f.finding_id = f"K{n}"
    return above, below


def run_detection(
    model: Any, rgb: np.ndarray, record: dict[str, Any], min_conf: float = 0.05, device: str | None = None
) -> DetectionOutput:
    """Run the detector on an RGB array using the deployment record recipe.

    ``model`` is an Ultralytics YOLO instance (anything with a compatible
    ``predict``). Detections between ``min_conf`` and the operating threshold
    are returned separately as "below threshold" candidates.
    """
    imgsz = int(record.get("imgsz", 640))
    threshold = float(record.get("operating_threshold", 0.25))
    h, w = rgb.shape[:2]
    model_input = preprocess_for_detector(rgb, record.get("preprocessing", {}), imgsz)
    kwargs = {"device": device} if device else {}
    if record.get("tta"):
        kwargs["augment"] = True  # same test-time augmentation as the validated configuration
    results = model.predict(source=model_input, imgsz=imgsz, conf=min(min_conf, threshold), verbose=False, **kwargs)
    res = results[0]
    boxes = getattr(res, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return DetectionOutput([], [], threshold)
    xyxy = boxes.xyxy.detach().cpu().numpy() if hasattr(boxes.xyxy, "detach") else np.asarray(boxes.xyxy)
    conf = boxes.conf.detach().cpu().numpy() if hasattr(boxes.conf, "detach") else np.asarray(boxes.conf)
    scaled = scale_boxes_to_image(xyxy, imgsz, w, h)
    above, below = build_findings(scaled, conf, threshold)
    return DetectionOutput(above, below, threshold)


def resolve_detector_record(deployment: dict | None) -> dict[str, Any]:
    if deployment and isinstance(deployment.get("detector"), dict):
        rec = dict(DEFAULT_DETECTOR_RECORD)
        rec.update(deployment["detector"])
        return rec
    return dict(DEFAULT_DETECTOR_RECORD)


def detector_weights_available(record: dict[str, Any]) -> bool:
    return Path(record.get("weights", "")).is_file()
