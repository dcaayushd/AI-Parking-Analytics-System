from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from app.ai_models.yolov8 import YOLOv8VehicleDetector
from app.config import settings
from app.models import ObservationBatchRequest, ParkingSlot, SlotObservationInput, VehicleDetection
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
        self.analyzer = analyzer or FrameAnalyzer()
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
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise ValueError(f"Could not open video stream: {source}")

        slots = config.slots_override or self._candidate_slots_for_camera(config.camera_id)
        if not slots:
            if not settings.allow_uncalibrated:
                raise ValueError("No calibrated slots available for this camera.")
            # Detection-only fallback for uncalibrated lots.
            return self._process_stream_detection_only(capture, config, should_stop)
        frames_read = 0
        frames_processed = 0
        events_emitted = 0
        detections_seen = 0
        writer: cv2.VideoWriter | None = None
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        overlay_fps = max((source_fps if source_fps > 0 else 20.0) / max(config.sample_every, 1), 1.0)

        try:
            while True:
                if should_stop is not None and should_stop():
                    break
                ok, frame = capture.read()
                if not ok:
                    break
                frames_read += 1
                if config.max_frames is not None and frames_read > config.max_frames:
                    break
                if frames_read % config.sample_every != 0:
                    continue

                frame_slots = self._slots_for_frame(config.camera_id, slots, frame)
                detections = self.detector.detect_frame(frame)
                detections_seen += len(detections)
                occupancy_mask = self.analyzer.parking_occupancy_mask(frame)
                fusion_detections = self._fusion_detections(
                    detections,
                    frame,
                    occupancy_mask,
                    frame_slots,
                )
                scores = self.analyzer.score_slots(
                    frame,
                    occupancy_mask,
                    frame_slots,
                    normalize=True,
                    detections=fusion_detections,
                )
                request = ObservationBatchRequest(
                    camera_id=config.camera_id,
                    frame_id=f"frame-{frames_read}",
                    model_version=config.model_version or self._fusion_model_version(fusion_detections),
                    observations=[
                        SlotObservationInput(
                            slot_id=score.slot_id,
                            occupancy_score=score.occupancy_score,
                            quality_score=score.quality_score,
                            edge_score=score.edge_score,
                            detection_overlap=score.detection_overlap,
                            detection_confidence=score.detection_confidence,
                            fusion_source=score.fusion_source,
                        )
                        for score in scores
                    ],
                )
                response = self.parking_service.process_observations(request)
                if submit_observations is None:
                    events_emitted += len(response.events)
                else:
                    events_emitted += submit_observations(request)

                if config.overlay_output is not None or config.snapshot_output is not None:
                    states_by_slot = {
                        state.slot_id: state for state in self.parking_service.list_states()
                    }
                    rendered_overlay = self.overlay_renderer.render(
                        frame,
                        frame_slots,
                        states_by_slot,
                        detections=detections,
                    )

                    if writer is None:
                        if config.overlay_output is not None:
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
            overlay_path=str(config.overlay_output) if config.overlay_output is not None else None,
        )

    def _process_stream_detection_only(
        self,
        capture: cv2.VideoCapture,
        config: VideoProcessingConfig,
        should_stop: Callable[[], bool] | None,
    ) -> VideoProcessingResult:
        frames_read = 0
        frames_processed = 0
        detections_seen = 0
        writer: cv2.VideoWriter | None = None
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        overlay_fps = max((source_fps if source_fps > 0 else 20.0) / max(config.sample_every, 1), 1.0)
        try:
            while True:
                if should_stop is not None and should_stop():
                    break
                ok, frame = capture.read()
                if not ok:
                    break
                frames_read += 1
                if config.max_frames is not None and frames_read > config.max_frames:
                    break
                if frames_read % config.sample_every != 0:
                    continue

                detections = self.detector.detect_frame(frame)
                detections_seen += len(detections)

                if config.overlay_output is not None or config.snapshot_output is not None:
                    rendered_overlay = self.overlay_renderer.render(
                        frame,
                        [],
                        {},
                        detections=detections,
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
            events_emitted=0,
            detections=detections_seen,
            overlay_path=str(config.overlay_output) if config.overlay_output is not None else None,
        )

    def _fusion_detections(
        self,
        detections: list[VehicleDetection],
        frame: np.ndarray,
        occupancy_mask: np.ndarray,
        slots: list[ParkingSlot],
    ) -> list[VehicleDetection] | None:
        if detections:
            return detections
        if self.detector.load_error is None:
            if self._edge_fallback_is_more_reliable(frame, occupancy_mask, slots):
                return None
            return detections
        return None

    def _fusion_model_version(self, fusion_detections: list[VehicleDetection] | None) -> str:
        if fusion_detections is None:
            return f"{self.detector.model_version}+calibrated-edge-fallback-v1"
        return self.detector.model_version

    def _edge_fallback_is_more_reliable(
        self,
        frame: np.ndarray,
        occupancy_mask: np.ndarray,
        slots: list[ParkingSlot],
    ) -> bool:
        edge_scores = self.analyzer.score_slots(
            frame,
            occupancy_mask,
            slots,
            normalize=True,
            detections=None,
        )
        likely_occupied = sum(
            1 for score in edge_scores if score.occupancy_score >= settings.occupancy_enter_threshold
        )
        return (
            likely_occupied / max(len(edge_scores), 1)
            >= settings.ai_empty_detector_edge_fallback_fraction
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
        camera = self.parking_service.repository.cameras.get(camera_id)
        if camera is None:
            return self.parking_service.list_slots()
        return self.parking_service.list_slots(site_id=camera.site_id)
