from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.config import settings
from app.models import BoundingBox, VehicleDetection

VEHICLE_CLASS_IDS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def load_yolo_model(model_path: str) -> Any:
    """Load a provisioned model without triggering an implicit weights download."""
    path = Path(model_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Missing YOLO weights: {path}")
    return import_module("ultralytics").YOLO(str(path))


@dataclass(frozen=True)
class DetectorRuntime:
    model_path: str = settings.yolo_model_path
    confidence: float = settings.yolo_confidence
    iou: float = settings.yolo_iou
    device: str = settings.inference_device


class YOLOv8VehicleDetector:
    """Lazy Ultralytics YOLOv8 adapter with a deterministic OpenCV fallback.

    The fallback keeps the API/test path runnable on machines that have no GPU or model weights.
    Production deployments should install `.[ai]` and mount a fine-tuned YOLOv8 model.
    """

    def __init__(self, runtime: DetectorRuntime | None = None) -> None:
        self.runtime = runtime or DetectorRuntime()
        self._model: Any | None = None
        self._load_error: str | None = None

    @property
    def model_version(self) -> str:
        return f"yolov8:{Path(self.runtime.model_path).name}"

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def detect_frame(self, frame: np.ndarray) -> list[VehicleDetection]:
        model = self._load_model()
        if model is None:
            return self._opencv_fallback(frame)

        results = model.predict(
            frame,
            conf=self.runtime.confidence,
            iou=self.runtime.iou,
            device=self.runtime.device,
            verbose=False,
        )
        detections: list[VehicleDetection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls[0].item())
                if class_id not in VEHICLE_CLASS_IDS:
                    continue
                x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                detections.append(
                    VehicleDetection(
                        class_name=VEHICLE_CLASS_IDS[class_id],
                        confidence=float(box.conf[0].item()),
                        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    )
                )
        return detections

    def detect_image(self, image_path: Path) -> tuple[np.ndarray, list[VehicleDetection]]:
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"Could not read image: {image_path}")
        return frame, self.detect_frame(frame)

    def _load_model(self) -> Any | None:
        if self._model is not None:
            return self._model
        if self._load_error is not None:
            return None
        try:
            self._model = load_yolo_model(self.runtime.model_path)
            return self._model
        except Exception as exc:  # noqa: BLE001
            self._load_error = str(exc)
            return None

    def _opencv_fallback(self, frame: np.ndarray) -> list[VehicleDetection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 60, 160)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[VehicleDetection] = []
        frame_area = frame.shape[0] * frame.shape[1]
        min_area = max(frame_area * 0.0004, 900)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            if area < min_area or w < 20 or h < 20:
                continue
            confidence = min(0.85, max(0.25, area / max(frame_area * 0.02, 1)))
            detections.append(
                VehicleDetection(
                    class_name="vehicle",
                    confidence=round(confidence, 4),
                    bbox=BoundingBox(x1=float(x), y1=float(y), x2=float(x + w), y2=float(y + h)),
                )
            )
        detections.sort(key=lambda det: det.confidence, reverse=True)
        return detections[:100]


def detection_timestamp() -> datetime:
    return datetime.now(timezone.utc)
