from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Callable
from uuid import uuid4

import cv2
import numpy as np

from app.ai_models.yolov8 import YOLOv8VehicleDetector
from app.config import settings
from app.models import (
    ObservationBatchRequest,
    ObservationBatchResponse,
    ParkingSlot,
    VehicleDetection,
)
from app.services.parking import CameraLayout, ParkingService, StaleFrame
from app.vision.frame_analyzer import FrameAnalyzer
from app.vision.overlay import ParkingOverlayRenderer
from app.vision.slot_scaling import scale_slots_to_frame

ObservationSubmitter = Callable[[ObservationBatchRequest], int]
FrameObserver = Callable[
    [np.ndarray, list[ParkingSlot], list[VehicleDetection], ObservationBatchResponse], None
]


class VideoStreamError(ValueError):
    """Video input failures whose messages are safe to expose in capture status."""


@dataclass(frozen=True)
class VideoProcessingConfig:
    camera_id: str
    model_version: str | None = None
    sample_every: int = 5
    max_frames: int | None = None
    overlay_output: Path | None = None
    snapshot_output: Path | None = None
    slots_override: list[ParkingSlot] | None = None
    frame_prefix: str = ""
    trace_id: str | None = None

    def __post_init__(self) -> None:
        if self.sample_every < 1:
            raise ValueError("sample_every must be positive.")
        if self.max_frames is not None and self.max_frames < 1:
            raise ValueError("max_frames must be positive.")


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
        on_progress: Callable[[VideoProcessingResult], None] | None = None,
        on_observed: FrameObserver | None = None,
    ) -> VideoProcessingResult:
        stream_id = f"stream-{uuid4().hex}"
        frames_read = frames_processed = events_emitted = detections_seen = 0
        writer: cv2.VideoWriter | None = None

        def result() -> VideoProcessingResult:
            return VideoProcessingResult(
                frames_read=frames_read,
                frames_processed=frames_processed,
                events_emitted=events_emitted,
                detections=detections_seen,
                overlay_path=str(config.overlay_output) if writer is not None else None,
            )

        def stopped() -> bool:
            return should_stop is not None and should_stop()

        if stopped():
            return result()
        self._layout(config)
        scheme, separator, _ = source.partition("://")
        live = scheme.lower() in {"rtsp", "rtsps", "rtmp", "rtmps", "udp", "tcp"} and bool(
            separator
        )
        if separator and scheme.lower() != "file":
            # CAP_ANY may retry a failed request through a local file backend
            # that prints the entire authenticated URL to native stderr.
            if cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG):
                backend = cv2.CAP_FFMPEG
            elif cv2.videoio_registry.hasBackend(cv2.CAP_GSTREAMER):
                backend = cv2.CAP_GSTREAMER
            else:
                raise VideoStreamError("Network video requires FFmpeg or GStreamer in OpenCV.")
            # OpenCV's FFmpeg/GStreamer timeouts must be supplied at open time.
            timeout_ms = int(min(max(1, 1000 * settings.realtime_max_startup_seconds), 2**31 - 1))
            capture = cv2.VideoCapture(
                source,
                backend,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    timeout_ms,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    timeout_ms,
                ],
            )
        else:
            capture = cv2.VideoCapture(source)
        try:
            if not capture.isOpened():
                raise VideoStreamError("Could not open video stream.")
            fps = capture.get(cv2.CAP_PROP_FPS)
            overlay_fps = max(
                (fps if isfinite(fps) and fps > 0 else 20.0) / config.sample_every, 1.0
            )
            while config.max_frames is None or frames_read < config.max_frames:
                if stopped():
                    break
                ok, frame = capture.read()
                if stopped():
                    break
                if not ok or frame is None or frame.size == 0:
                    if frames_read == 0:
                        raise VideoStreamError("No decodable video frames.")
                    if live:
                        raise VideoStreamError("Camera stream disconnected.")
                    break
                frames_read += 1
                if on_progress:
                    on_progress(result())
                if frames_read % config.sample_every != 0:
                    continue

                observed_at = datetime.now(timezone.utc)
                layout = self._layout(config)
                height, width = frame.shape[:2]
                frame_slots = scale_slots_to_frame(
                    config.slots_override if config.slots_override is not None else layout.slots,
                    layout.camera,
                    frame_width=width,
                    frame_height=height,
                )
                detections = self.detector.detect_frame(frame)
                if stopped():
                    break
                detections_seen += len(detections)
                reliable = detections if self.detector.load_error is None else None
                states_by_slot = {}
                if frame_slots:
                    analysis = self.analyzer.analyze(
                        frame, frame_slots, reliable, self.detector.model_version
                    )
                    versions = {slot.layout_version for slot in frame_slots}
                    observations = [
                        score.observation(stream_id=stream_id) for score in analysis.scores
                    ]
                    for observation in observations:
                        observation.observed_at = observed_at
                    request = ObservationBatchRequest(
                        camera_id=config.camera_id,
                        frame_id=f"{config.frame_prefix}frame-{frames_read}",
                        model_version=config.model_version or analysis.model_version,
                        layout_version=next(iter(versions)) if len(versions) == 1 else None,
                        observations=observations,
                        blur_score=analysis.quality.blur_score,
                        brightness_score=analysis.quality.brightness_score,
                    )
                    if stopped():
                        break
                    try:
                        response = self.parking_service.process_observations(
                            request, trace_id=config.trace_id, expected_layout=layout
                        )
                    except StaleFrame:
                        # A recalibration or a newer frame won the race. Resume
                        # with fresh polygons instead of counting this sample.
                        continue
                    if submit_observations is None:
                        events_emitted += len(response.events)
                    else:
                        events_emitted += submit_observations(request)
                    if on_observed:
                        on_observed(frame, frame_slots, reliable or [], response)
                    states_by_slot = {state.slot_id: state for state in response.states}

                if config.overlay_output is not None or config.snapshot_output is not None:
                    rendered_overlay = self.overlay_renderer.render(
                        frame,
                        frame_slots,
                        states_by_slot,
                        detections=[
                            d for d in reliable or [] if d.confidence >= settings.yolo_confidence
                        ],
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
                if on_progress:
                    on_progress(result())
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        return result()

    def _layout(self, config: VideoProcessingConfig) -> CameraLayout:
        layout = self.parking_service.camera_layout(config.camera_id)
        slots = config.slots_override if config.slots_override is not None else layout.slots
        if not slots and not settings.allow_uncalibrated:
            raise VideoStreamError("No calibrated slots available for this camera.")
        return layout

    def _candidate_slots_for_camera(self, camera_id: str) -> list[ParkingSlot]:
        return self.parking_service.list_slots(camera_id=camera_id)
