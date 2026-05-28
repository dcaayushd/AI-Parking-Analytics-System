from dataclasses import dataclass
from datetime import datetime
from typing import Protocol


@dataclass(frozen=True)
class DetectorConfig:
    model_name: str
    model_version: str
    input_width: int
    input_height: int
    confidence_threshold: float
    device: str = "cpu"


@dataclass(frozen=True)
class Detection:
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    observed_at: datetime
    model_version: str


class VehicleDetector(Protocol):
    config: DetectorConfig

    def detect(self, frame_id: str, image: object) -> list[Detection]:
        ...


def validate_detection(detection: Detection) -> bool:
    x1, y1, x2, y2 = detection.bbox_xyxy
    return detection.confidence >= 0.0 and x2 > x1 and y2 > y1
