from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from uuid import uuid4

import cv2
import numpy as np

from app.ai_models.yolov8 import YOLOv8VehicleDetector
from app.config import settings
from app.models import ObservationBatchRequest, ParkingSlot
from app.services.parking import ParkingService
from app.vision.frame_analyzer import FrameAnalyzer
from app.vision.overlay import ParkingOverlayRenderer
from app.vision.slot_scaling import scale_slots_to_frame

ObservationSubmitter = Callable[[ObservationBatchRequest], int]


@dataclass(frozen=True)
class VideoProcessingConfig:
    camera_id: str
    model_version: str | None = None
    sample_every: int = 5
    max_frames: int | None = None
    overlay_output: Path | None = None
    snapshot_output: Path | None = None
    slots_override: list[ParkingSlot] | None = None


@dataclass(frozen=True)
class VideoProcessingResult:
    frames_read: int
    frames_processed: int
    events_emitted: int
    detections: int = 0
    overlay_path: str | None = None


class VideoProcessor:
    def __init__(
        self,
        parking_service: ParkingService,
        analyzer: FrameAnalyzer | None = None,
        overlay_renderer: ParkingOverlayRenderer | None = None,
        detector: YOLOv8VehicleDetector | None = None,
    ) -> None:
        self.parking_service = parking_service
        self.analyzer = analyzer or FrameAnalyzer.from_settings()
        self.overlay_renderer = overlay_renderer or ParkingOverlayRenderer()
        self.detector = detector or YOLOv8VehicleDetector()

    def process(
        self,
        video_path: Path,
        config: VideoProcessingConfig,
        submit_observations: ObservationSubmitter | None = None,
    ) -> VideoProcessingResult:
        return self.process_stream(str(video_path), config, submit_observations=submit_observations)

    def process_stream(
        self,
        source: str,
        config: VideoProcessingConfig,
        should_stop: Callable[[], bool] | None = None,
        submit_observations: ObservationSubmitter | None = None,
    ) -> VideoProcessingResult:
        stream_id = f"stream-{uuid4().hex}"
        slots = (
            config.slots_override
            if config.slots_override is not None
            else self._candidate_slots_for_camera(config.camera_id)
        )
        if not slots and not settings.allow_uncalibrated:
            raise ValueError("No calibrated slots available for this camera.")
        if config.sample_every < 1:
            raise ValueError("sample_every must be positive.")
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise ValueError(f"Could not open video stream: {source}")

        frames_read = 0
        frames_processed = 0
        events_emitted = 0
        detections_seen = 0
        writer: cv2.VideoWriter | None = None
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        overlay_fps = max(
            (source_fps if source_fps > 0 else 20.0) / max(config.sample_every, 1), 1.0
        )

        try:
            while config.max_frames is None or frames_read < config.max_frames:
                if should_stop is not None and should_stop():
                    break
                ok, frame = capture.read()
                if not ok:
                    break
                frames_read += 1
                if frames_read % config.sample_every != 0:
                    continue

                frame_slots = self._slots_for_frame(config.camera_id, slots, frame)
                detections = self.detector.detect_frame(frame)
                detections_seen += len(detections)
                states_by_slot = {}
                if frame_slots:
                    analysis = self.analyzer.analyze(
                        frame,
                        frame_slots,
                        detections if self.detector.load_error is None else None,
                        self.detector.model_version,
                    )
                    request = ObservationBatchRequest(
                        camera_id=config.camera_id,
                        frame_id=f"frame-{frames_read}",
                        model_version=config.model_version or analysis.model_version,
                        observations=[
                            score.observation(stream_id=stream_id) for score in analysis.scores
                        ],
                        blur_score=analysis.quality.blur_score,
                        brightness_score=analysis.quality.brightness_score,
                    )
                    response = self.parking_service.process_observations(request)
                    if submit_observations is None:
                        events_emitted += len(response.events)
                    else:
                        events_emitted += submit_observations(request)
                    states_by_slot = {state.slot_id: state for state in response.states}

                if config.overlay_output is not None or config.snapshot_output is not None:
                    rendered_overlay = self.overlay_renderer.render(
                        frame,
                        frame_slots,
                        states_by_slot,
                        detections=detections if self.detector.load_error is None else [],
                    )

                    if writer is None and config.overlay_output is not None:
                        config.overlay_output.parent.mkdir(parents=True, exist_ok=True)
                        height, width = frame.shape[:2]
                        writer = cv2.VideoWriter(
                            str(config.overlay_output),
                            cv2.VideoWriter.fourcc(*"mp4v"),
                            overlay_fps,
                            (width, height),
                        )
                        if not writer.isOpened():
                            raise ValueError(
                                f"Could not write overlay video: {config.overlay_output}"
                            )
                    if writer is not None:
                        writer.write(rendered_overlay)
                    if config.snapshot_output is not None:
                        config.snapshot_output.parent.mkdir(parents=True, exist_ok=True)
                        ok = cv2.imwrite(str(config.snapshot_output), rendered_overlay)
                        if not ok:
                            raise ValueError(
                                f"Could not write overlay snapshot: {config.snapshot_output}"
                            )
                frames_processed += 1
        finally:
            if writer is not None:
                writer.release()
            capture.release()

        return VideoProcessingResult(
            frames_read=frames_read,
            frames_processed=frames_processed,
            events_emitted=events_emitted,
            detections=detections_seen,
            overlay_path=str(config.overlay_output) if writer is not None else None,
        )

    def _slots_for_frame(
        self,
        camera_id: str,
        slots: list[ParkingSlot],
        frame: np.ndarray,
    ) -> list[ParkingSlot]:
        height, width = frame.shape[:2]
        camera = self.parking_service.repository.cameras.get(camera_id)
        return scale_slots_to_frame(slots, camera, frame_width=width, frame_height=height)

    def _candidate_slots_for_camera(self, camera_id: str) -> list[ParkingSlot]:
        return self.parking_service.list_slots(camera_id=camera_id)
