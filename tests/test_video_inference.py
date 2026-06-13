from pathlib import Path

import cv2
import numpy as np
import pytest

from app.ai_models.yolov8 import DetectorRuntime, YOLOv8VehicleDetector
from app.models import (
    BoundingBox,
    Camera,
    OccupancyState,
    ParkingSlot,
    Point,
    Polygon,
    VehicleDetection,
)
from app.repository import ParkingRepository
from app.services.parking import ParkingService
from app.services.vision_pipeline import VisionPipeline
from app.vision.video_processor import VideoProcessingConfig, VideoProcessor


class SequenceDetector(YOLOv8VehicleDetector):
    def __init__(self) -> None:
        super().__init__()
        self.seen = 0

    def detect_frame(self, frame: np.ndarray) -> list[VehicleDetection]:
        self.seen += 1
        if self.seen != 2:
            return []
        return [
            VehicleDetection(
                class_name="car", confidence=0.95, bbox=BoundingBox(x1=30, y1=25, x2=90, y2=85)
            )
        ]


def video_service() -> ParkingService:
    repository = ParkingRepository()
    repository.upsert_camera(Camera(id="cam", name="Cam", site_id="test"))
    repository.upsert_slot(
        ParkingSlot(
            id="slot",
            site_id="test",
            zone_id="test",
            layout_version="v1",
            polygon=Polygon(
                points=[Point(x=30, y=25), Point(x=90, y=25), Point(x=90, y=85), Point(x=30, y=85)]
            ),
        )
    )
    return ParkingService(repository)


def test_image_video_and_stream_share_quality_and_detector_rules(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.config import settings

    monkeypatch.setattr(settings, "processed_dir", str(tmp_path))
    monkeypatch.setattr(settings, "slot_classifier_path", None)
    frame = np.full((110, 140, 3), 128, dtype=np.uint8)
    frame[:15, ::2] = 240  # Texture outside the slot to keep the quality gate open.
    blurred = np.full_like(frame, 100)

    class Capture:
        def __init__(self, source: str) -> None:
            self.frames = iter([frame, frame, blurred, frame, frame])
            self.released = False
            self.count = 0
            captures.append(self)

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            return 25.0

        def read(self) -> tuple[bool, np.ndarray]:
            self.count += 1
            return True, next(self.frames)

        def release(self) -> None:
            self.released = True

    captures: list[Capture] = []
    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    video = video_service()
    pipeline = VisionPipeline(video.repository, video, detector=SequenceDetector())
    result = pipeline.analyze_video(Path("a.mp4"), "cam", 1, 4, write_overlay=False)
    assert result.frames_read == result.frames_processed == 4
    assert result.overlay_uri is None
    assert all(event.trace_id == result.trace_id for event in result.events)
    assert [event.event_type for event in result.events] == ["arrival", "unknown", "departure"]
    assert result.events[1].evidence.quality_score == 0.0
    assert video.list_states()[0].state == OccupancyState.free

    live = video_service()
    processed = VideoProcessor(live, detector=SequenceDetector()).process_stream(
        "cam", VideoProcessingConfig(camera_id="cam", sample_every=1, max_frames=4)
    )
    assert processed.events_emitted == len(result.events)
    assert [event.event_type for event in live.event_snapshot()] == [
        event.event_type for event in result.events
    ]
    assert len(captures) == 2
    assert all(capture.released and capture.count == 4 for capture in captures)

    service = video_service()
    detector = YOLOv8VehicleDetector(DetectorRuntime(model_path=str(tmp_path / "missing.pt")))
    frame[25:85, 30:90] = 10
    assert cv2.imwrite(str(tmp_path / "img.png"), frame)
    image = VisionPipeline(service.repository, service, detector=detector).analyze_image(
        tmp_path / "img.png", "cam"
    )
    assert detector.load_error
    assert image.detections
    assert image.illegal_parking == []
    assert "calibrated-edge-fallback" in image.slot_states[0].model_version
    assert image.trace_id == image.slot_states[0].trace_id
