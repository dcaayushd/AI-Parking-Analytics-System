from collections.abc import Sequence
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


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("segments", [(5,), (4, 1)])
def test_video_classifier_waits_for_confirmation_before_counting_an_arrival(
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
    segments: tuple[int, ...],
) -> None:
    from app.config import settings
    from app.vision.frame_analyzer import FrameAnalyzer
    from app.vision.slot_classifier import SlotClassifier

    # A one-frame intrusion, then an actual arrival. All occupied scores exceed
    # the normal strong-enter threshold. Exercise both video entry points.
    signals = iter((0.02, 0.99, 0.02, 0.99, 0.98))
    frame = np.random.default_rng(9).integers(0, 256, (110, 140, 3), dtype=np.uint8)

    class Classifier(SlotClassifier):
        def predict(self, frame: np.ndarray, slots: Sequence[ParkingSlot]) -> list[float | None]:
            return [next(signals)]

    class Capture:
        def __init__(self, source: str) -> None:
            pass

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            return 25.0

        def read(self) -> tuple[bool, np.ndarray]:
            return True, frame

        def release(self) -> None:
            pass

    monkeypatch.setattr(settings, "slot_classifier_path", None)
    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    service = video_service()
    analyzer = FrameAnalyzer(classifier=Classifier("test-cnn", frozenset()))
    if live:
        processor = VideoProcessor(service, analyzer=analyzer, detector=SequenceDetector())
        for frames in segments:
            processor.process_stream(
                "cam", VideoProcessingConfig("cam", sample_every=1, max_frames=frames)
            )
    else:
        pipeline = VisionPipeline(service.repository, service, detector=SequenceDetector())
        pipeline.frame_analyzer = analyzer
        for frames in segments:
            pipeline.analyze_video(Path("test.mp4"), "cam", 1, frames, write_overlay=False)
    events = [e for e in service.event_snapshot() if e.event_type != "unknown"]
    if len(segments) > 1:
        # The same camera and filename do not make separate clips consecutive.
        assert not events
        assert service.list_states()[0].state == OccupancyState.unknown
        return
    assert [e.event_type for e in events] == ["arrival"]
    assert events[0].frame_id and events[0].frame_id.endswith("frame-5")
    assert events[0].model_version == "test-cnn"
    assert events[0].evidence.confirmation_stream_id
    assert events[0].evidence.occupancy_score == 0.98


@pytest.mark.parametrize("live", [False, True])
def test_recalibration_during_inference_discards_old_pixels_and_refreshes_slots(
    monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    from unittest.mock import Mock

    from app.config import settings
    from app.models import ParkingSlotCreate
    from app.vision.frame_analyzer import FrameAnalysis, FrameAnalyzer

    service = video_service()
    frame = np.random.default_rng(7).integers(0, 256, (110, 140, 3), dtype=np.uint8)
    capture = Mock()
    capture.get.return_value = 20.0
    capture.read.return_value = (True, frame)
    monkeypatch.setattr(cv2, "VideoCapture", lambda source: capture)
    monkeypatch.setattr(settings, "slot_classifier_path", None)
    detector = SequenceDetector()
    seen: list[float] = []

    class RelocatingAnalyzer(FrameAnalyzer):
        def analyze(
            self,
            frame: np.ndarray,
            slots: list[ParkingSlot],
            detections: list[VehicleDetection] | None = None,
            detector_version: str = "opencv",
        ) -> FrameAnalysis:
            result = super().analyze(frame, slots, detections, detector_version)
            seen.append(slots[0].polygon.points[0].x)
            if len(seen) == 1:
                # Keep the same layout version, as an interactive editor might.
                moved = ParkingSlotCreate(**slots[0].model_dump())
                moved.polygon.points[0].x = 35
                service.create_slot(moved)
            return result

    if live:
        result = VideoProcessor(
            service, analyzer=RelocatingAnalyzer(), detector=detector
        ).process_stream("cam", VideoProcessingConfig("cam", sample_every=1, max_frames=2))
        processed = result.frames_processed
    else:
        pipeline = VisionPipeline(service.repository, service, detector=detector)
        pipeline.frame_analyzer = RelocatingAnalyzer()
        processed = pipeline.analyze_video(
            Path("a.mp4"), "cam", 1, 2, write_overlay=False
        ).frames_processed
    assert seen == [30, 35]
    assert processed == 1
    assert service.event_snapshot() == []
    assert len(service.list_states()) == 1
    capture.release.assert_called_once()
