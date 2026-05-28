from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

from app.ai_models.yolov8 import DetectorRuntime, VEHICLE_CLASS_IDS
from app.models import BoundingBox, VehicleTrack


@dataclass(frozen=True)
class TrackerRuntime:
    model_path: str
    tracker_config: str = "bytetrack.yaml"
    confidence: float = 0.1
    iou: float = 0.5
    device: str = "cpu"


class ByteTrackVehicleTracker:
    """Ultralytics ByteTrack adapter.

    Ultralytics exposes ByteTrack through `model.track(..., tracker="bytetrack.yaml")`.
    This adapter keeps that dependency lazy and returns typed `VehicleTrack` objects.
    """

    def __init__(self, runtime: TrackerRuntime | None = None) -> None:
        detector_runtime = DetectorRuntime()
        self.runtime = runtime or TrackerRuntime(
            model_path=detector_runtime.model_path,
            confidence=0.1,
            iou=detector_runtime.iou,
            device=detector_runtime.device,
        )
        self._model: Any | None = None
        self._load_error: str | None = None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def track_frame(self, frame: np.ndarray, camera_id: str) -> list[VehicleTrack]:
        model = self._load_model()
        if model is None:
            return []

        results = model.track(
            frame,
            persist=True,
            tracker=self.runtime.tracker_config,
            conf=self.runtime.confidence,
            iou=self.runtime.iou,
            device=self.runtime.device,
            verbose=False,
        )
        tracks: list[VehicleTrack] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None or boxes.id is None:
                continue
            for box, track_id in zip(boxes, boxes.id, strict=False):
                class_id = int(box.cls[0].item())
                if class_id not in VEHICLE_CLASS_IDS:
                    continue
                x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                tracks.append(
                    VehicleTrack(
                        track_id=int(track_id.item()),
                        camera_id=camera_id,
                        class_name=VEHICLE_CLASS_IDS[class_id],
                        confidence=float(box.conf[0].item()),
                        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                        center_x=center_x,
                        center_y=center_y,
                        observed_at=datetime.now(timezone.utc),
                    )
                )
        return tracks

    def _load_model(self) -> Any | None:
        if self._model is not None:
            return self._model
        try:
            from ultralytics import YOLO  # type: ignore[attr-defined]

            self._model = YOLO(self.runtime.model_path)
            return self._model
        except Exception as exc:  # noqa: BLE001
            self._load_error = str(exc)
            return None
