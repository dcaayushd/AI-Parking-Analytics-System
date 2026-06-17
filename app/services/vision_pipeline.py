from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from app.ai_models.yolov8 import YOLOv8VehicleDetector
from app.config import settings
from app.models import (
    BoundingBox,
    ImageAnalysisResponse,
    IllegalParkingEvent,
    ObservationBatchRequest,
    ObservationBatchResponse,
    ParkingEvent,
    ParkingSlot,
    SlotOccupancy,
    SlotObservationInput,
    VideoAnalysisResponse,
    VehicleDetection,
)
from app.repository import ParkingRepository
from app.services.parking import CameraLayout, ParkingService
from app.services.vision_integration import VisionIntegrationService
from app.tracking.bytetrack import ByteTrackVehicleTracker
from app.utils.geometry import bbox_overlaps_slot
from app.vision.frame_analyzer import FrameAnalyzer
from app.vision.overlay import ParkingOverlayRenderer
from app.vision.pklot import PKLotAnnotation, parse_pklot_xml
from app.vision.slot_scaling import scale_slots_to_frame
from app.vision.unified_pipeline import UnifiedVisionPipeline
from app.vision.video_processor import VideoProcessingConfig, VideoProcessor


logger = logging.getLogger(__name__)


class VisionPipeline:
    def __init__(
        self,
        repository: ParkingRepository,
        parking_service: ParkingService,
        detector: YOLOv8VehicleDetector | None = None,
        tracker: ByteTrackVehicleTracker | None = None,
        overlay_renderer: ParkingOverlayRenderer | None = None,
        unified_pipeline: UnifiedVisionPipeline | None = None,
        vision_integration: VisionIntegrationService | None = None,
    ) -> None:
        self.repository = repository
        self.parking_service = parking_service
        self.detector = detector or YOLOv8VehicleDetector()
        self.tracker = tracker or ByteTrackVehicleTracker()
        self.frame_analyzer = FrameAnalyzer.from_settings()
        self.overlay_renderer = overlay_renderer or ParkingOverlayRenderer()
        self.unified_pipeline = unified_pipeline
        self.vision_integration = vision_integration

    def analyze_image(
        self,
        image_path: Path,
        camera_id: str,
        source_filename: str | None = None,
        *,
        replay_pklot: bool = False,
        is_reference: bool = False,
    ) -> ImageAnalysisResponse:
        """Score pixels. The legacy source_filename argument never selects labels."""
        trace_id = f"trace-{uuid4().hex}"
        layout = self.parking_service.camera_layout(camera_id)
        observed_at = datetime.now(timezone.utc)
        frame, detections = self.detector.detect_image(image_path)
        height, width = frame.shape[:2]
        frame_slots = scale_slots_to_frame(layout.slots, layout.camera, width, height)
        if not frame_slots:
            if not settings.allow_uncalibrated:
                raise ValueError("No calibrated slots available for this camera.")
            logger.warning("No slots configured for %s; returning detections only.", camera_id)
            overlay_uri = self._write_image_overlay(
                frame=frame,
                slots=[],
                states=[],
                detections=detections,
                source_path=image_path,
            )
            height, width = frame.shape[:2]
            return ImageAnalysisResponse(
                image_id=image_path.name,
                width=width,
                height=height,
                detections=detections,
                slot_states=[],
                illegal_parking=[],
                overlay_uri=overlay_uri,
                trace_id=trace_id,
            )
        annotation = None
        if replay_pklot:
            if settings.app_env != "local":
                raise ValueError("PKLot label replay is restricted to the local demo.")
            annotation = parse_pklot_xml(image_path.with_suffix(".xml"), image_path=image_path)
        observation_response = self._observe_frame(
            frame,
            frame_slots,
            detections,
            camera_id,
            image_path.name,
            trace_id,
            layout=layout,
            observed_at=observed_at,
            annotation=annotation,
            is_reference=is_reference or replay_pklot,
        )
        height, width = frame.shape[:2]
        overlay_uri = self._write_image_overlay(
            frame=frame,
            slots=frame_slots,
            states=observation_response.states,
            detections=detections,
            source_path=image_path,
        )
        illegal = self.illegal_parking(
            camera_id=camera_id,
            detections=detections,
            slots=frame_slots,
            trace_id=trace_id,
            evidence_uri=overlay_uri,
        )
        return ImageAnalysisResponse(
            image_id=image_path.name,
            width=width,
            height=height,
            detections=detections,
            slot_states=observation_response.states,
            illegal_parking=illegal,
            overlay_uri=overlay_uri,
            trace_id=trace_id,
        )

    def analyze_video(
        self,
        video_path: Path,
        camera_id: str,
        sample_every: int,
        max_frames: int | None,
        write_overlay: bool = True,
    ) -> VideoAnalysisResponse:
        trace_id = f"trace-{uuid4().hex}"
        events: list[ParkingEvent] = []
        overlay_path = self._overlay_path(video_path, suffix=".mp4") if write_overlay else None

        def on_observed(
            frame: np.ndarray,
            slots: list[ParkingSlot],
            detections: list[VehicleDetection],
            response: ObservationBatchResponse,
        ) -> None:
            events.extend(response.events)
            self._process_intelligent_frame(
                frame, camera_id, slots, response.frame_id or video_path.name, detections
            )

        processor = VideoProcessor(
            self.parking_service,
            analyzer=self.frame_analyzer,
            detector=self.detector,
            overlay_renderer=self.overlay_renderer,
        )
        result = processor.process_stream(
            str(video_path),
            VideoProcessingConfig(
                camera_id=camera_id,
                sample_every=sample_every,
                max_frames=max_frames,
                overlay_output=overlay_path,
                frame_prefix=f"{video_path.name}:",
                trace_id=trace_id,
            ),
            on_observed=on_observed,
        )
        return VideoAnalysisResponse(
            video_id=video_path.name,
            frames_read=result.frames_read,
            frames_processed=result.frames_processed,
            detections=result.detections,
            events=events,
            overlay_uri=self._artifact_uri(overlay_path)
            if overlay_path is not None and result.overlay_path is not None
            else None,
            trace_id=trace_id,
        )

    def illegal_parking(
        self,
        camera_id: str,
        detections: list[VehicleDetection],
        slots: list[ParkingSlot] | None = None,
        *,
        trace_id: str | None = None,
        evidence_uri: str | None = None,
    ) -> list[IllegalParkingEvent]:
        slots = slots if slots is not None else self._candidate_slots_for_camera(camera_id)
        if not slots or self.detector.load_error is not None:
            return []
        events: list[IllegalParkingEvent] = []
        for detection in detections:
            if any(bbox_overlaps_slot(detection.bbox, slot) for slot in slots):
                continue
            if detection.confidence < settings.yolo_confidence:
                continue
            events.append(
                IllegalParkingEvent(
                    id=f"illegal-{uuid4().hex}",
                    trace_id=trace_id or f"trace-{uuid4().hex}",
                    model_version=self.detector.model_version,
                    config_version=settings.vision_config_version,
                    evidence_uri=evidence_uri or "#/bbox",
                    camera_id=camera_id,
                    class_name=detection.class_name,
                    confidence=detection.confidence,
                    bbox=BoundingBox(**detection.bbox.model_dump()),
                    reason="Vehicle centroid is outside every mapped parking polygon.",
                    observed_at=datetime.now(timezone.utc),
                )
            )
        return events

    def _observe_frame(
        self,
        frame: np.ndarray,
        slots: list[ParkingSlot],
        detections: list[VehicleDetection],
        camera_id: str,
        frame_id: str,
        trace_id: str,
        *,
        layout: CameraLayout,
        observed_at: datetime,
        annotation: PKLotAnnotation | None = None,
        is_reference: bool = False,
    ) -> ObservationBatchResponse:
        # Label replay is only requested for a local demonstration. Uploaded
        # filenames are never used to discover annotations.
        observations: list[SlotObservationInput] = []
        if annotation is not None:
            by_id = {f"{annotation.lot_id}-{space.id}": space for space in annotation.spaces}
            if not by_id.keys() <= {slot.id for slot in slots}:
                raise ValueError("PKLot annotation does not match the calibrated layout.")
            for slot_id, space in by_id.items():
                observations.append(
                    SlotObservationInput(
                        slot_id=slot_id,
                        occupancy_score={None: 0.5, True: 0.95, False: 0.05}[space.occupied],
                        quality_score=0.0 if space.occupied is None else 1.0,
                        fusion_source="pklot_label",
                    )
                )
            slots = [slot for slot in slots if slot.id not in by_id]

        analysis = self.frame_analyzer.analyze(
            frame,
            slots,
            detections if self.detector.load_error is None else None,
            self.detector.model_version,
        )
        observations.extend(score.observation() for score in analysis.scores)
        for observation in observations:
            observation.observed_at = observed_at
        model_version = analysis.model_version
        if annotation is not None:
            model_version = f"pklot-xml:{annotation.xml_path.name}"
            if slots:
                model_version += f"+visible-layout-vision-v5:{analysis.model_version}"

        response = self.parking_service.process_observations(
            ObservationBatchRequest(
                camera_id=camera_id,
                frame_id=frame_id,
                model_version=model_version,
                observations=observations,
                blur_score=analysis.quality.blur_score,
                brightness_score=analysis.quality.brightness_score,
            ),
            trace_id=trace_id,
            is_reference=is_reference,
            expected_layout=layout,
        )
        if annotation is None:
            self._process_intelligent_frame(
                frame,
                camera_id,
                slots,
                frame_id,
                detections if self.detector.load_error is None else [],
            )
        return response

    def _candidate_slots_for_camera(self, camera_id: str) -> list[ParkingSlot]:
        return self.parking_service.list_slots(camera_id=camera_id)

    def _process_intelligent_frame(
        self,
        frame: np.ndarray,
        camera_id: str,
        slots: list[ParkingSlot],
        frame_id: str,
        detections: list[VehicleDetection],
    ) -> None:
        if self.unified_pipeline is None or self.vision_integration is None:
            return

        detections_payload = [
            {
                "bbox": (
                    detection.bbox.x1,
                    detection.bbox.y1,
                    detection.bbox.x2,
                    detection.bbox.y2,
                ),
                "confidence": detection.confidence,
                "class_name": detection.class_name,
                "track_id": detection.track_id,
            }
            for detection in detections
        ]
        try:
            result = self.unified_pipeline.process_frame(
                frame=frame,
                camera_id=camera_id,
                slots=slots,
                frame_id=frame_id,
                detections_from_model=detections_payload,
            )
            self.vision_integration.process_vision_result(result)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Intelligent vision bridge failed for %s: %s", frame_id, exc)

    def _write_image_overlay(
        self,
        frame: np.ndarray,
        slots: list[ParkingSlot],
        states: list[SlotOccupancy],
        detections: list[VehicleDetection],
        source_path: Path,
    ) -> str:
        overlay_path = self._overlay_path(source_path, suffix=".jpg")
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        states_by_slot = {state.slot_id: state for state in states}
        overlay = self.overlay_renderer.render(
            frame,
            slots,
            states_by_slot,
            detections=self._overlay_detections(detections),
        )
        ok = cv2.imwrite(str(overlay_path), overlay)
        if not ok:
            raise ValueError(f"Could not write overlay image: {overlay_path}")
        return self._artifact_uri(overlay_path)

    def _overlay_detections(
        self,
        detections: list[VehicleDetection],
    ) -> list[VehicleDetection]:
        if self.detector.load_error is not None:
            return []
        return [
            detection
            for detection in detections
            if detection.confidence >= settings.yolo_confidence
        ]

    def _overlay_path(self, source_path: Path, suffix: str) -> Path:
        safe_stem = "".join(
            character if character.isalnum() or character in {"-", "_"} else "-"
            for character in source_path.stem
        )
        return Path(settings.processed_dir) / "overlays" / f"{safe_stem}-{uuid4().hex}{suffix}"

    def _artifact_uri(self, path: Path) -> str:
        return f"/artifacts/{path.relative_to(Path(settings.processed_dir)).as_posix()}"
