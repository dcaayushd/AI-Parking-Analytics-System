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
    ParkingSlot,
    SlotOccupancy,
    SlotObservationInput,
    VideoAnalysisResponse,
    VehicleDetection,
)
from app.repository import ParkingRepository
from app.services.parking import ParkingService
from app.services.vision_integration import VisionIntegrationService
from app.tracking.bytetrack import ByteTrackVehicleTracker
from app.utils.geometry import bbox_overlaps_slot
from app.vision.frame_analyzer import FrameAnalyzer
from app.vision.overlay import ParkingOverlayRenderer
from app.vision.pklot import PKLotAnnotation, parse_pklot_xml
from app.vision.slot_scaling import scale_slots_to_frame
from app.vision.unified_pipeline import UnifiedVisionPipeline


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
        self.frame_analyzer = FrameAnalyzer()
        self.overlay_renderer = overlay_renderer or ParkingOverlayRenderer()
        self.unified_pipeline = unified_pipeline
        self.vision_integration = vision_integration

    def analyze_image(
        self,
        image_path: Path,
        camera_id: str,
        source_filename: str | None = None,
    ) -> ImageAnalysisResponse:
        trace_id = f"trace-{uuid4().hex}"
        frame, detections = self.detector.detect_image(image_path)
        slots = self._candidate_slots_for_camera(camera_id)
        frame_slots = self._slots_for_frame(camera_id, slots, frame)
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
        pklot_response = self._analyze_pklot_annotation_image(
            annotation=self._pklot_annotation_for_image(image_path, source_filename),
            frame=frame,
            camera_id=camera_id,
            frame_slots=frame_slots,
            detections=detections,
            source_path=image_path,
            trace_id=trace_id,
        )
        if pklot_response is not None:
            return pklot_response
        mask = self.frame_analyzer.parking_occupancy_mask(frame)
        fusion_detections = self._fusion_detections(detections, frame, mask, frame_slots)
        scores = self.frame_analyzer.score_slots(
            frame,
            mask,
            frame_slots,
            normalize=True,
            detections=fusion_detections,
        )
        self._process_intelligent_frame(
            frame=frame,
            camera_id=camera_id,
            slots=frame_slots,
            frame_id=image_path.name,
            detections=detections,
        )
        observation_response = self.parking_service.process_observations(
            ObservationBatchRequest(
                camera_id=camera_id,
                frame_id=image_path.name,
                model_version=self._fusion_model_version(fusion_detections),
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
        )
        illegal = self.illegal_parking(
            camera_id=camera_id,
            detections=detections,
            slots=frame_slots,
        )
        height, width = frame.shape[:2]
        overlay_uri = self._write_image_overlay(
            frame=frame,
            slots=frame_slots,
            states=observation_response.states,
            detections=detections,
            source_path=image_path,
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
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        frames_read = 0
        frames_processed = 0
        detection_count = 0
        events = []
        slots = self._candidate_slots_for_camera(camera_id)
        if not slots and not settings.allow_uncalibrated:
            raise ValueError("No calibrated slots available for this camera.")
        writer: cv2.VideoWriter | None = None
        overlay_path = self._overlay_path(video_path, suffix=".mp4") if write_overlay else None
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        overlay_fps = max((source_fps if source_fps > 0 else 20.0) / max(sample_every, 1), 1.0)
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames_read += 1
                if max_frames is not None and frames_read > max_frames:
                    break
                if frames_read % max(sample_every, 1) != 0:
                    continue
                frame_slots = self._slots_for_frame(camera_id, slots, frame)
                detections = self.detector.detect_frame(frame)
                detection_count += len(detections)

                if frame_slots:
                    occupancy_mask = self.frame_analyzer.parking_occupancy_mask(frame)
                    fusion_detections = self._fusion_detections(
                        detections,
                        frame,
                        occupancy_mask,
                        frame_slots,
                    )
                    scores = self.frame_analyzer.score_slots(
                        frame,
                        occupancy_mask,
                        frame_slots,
                        normalize=True,
                        detections=fusion_detections,
                    )
                    frame_id = f"{video_path.name}:frame-{frames_read}"
                    self._process_intelligent_frame(
                        frame=frame,
                        camera_id=camera_id,
                        slots=frame_slots,
                        frame_id=frame_id,
                        detections=detections,
                    )
                    response = self.parking_service.process_observations(
                        ObservationBatchRequest(
                            camera_id=camera_id,
                            frame_id=frame_id,
                            model_version=self._fusion_model_version(fusion_detections),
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
                    )
                    events.extend(response.events)

                if overlay_path is not None:
                    if writer is None:
                        overlay_path.parent.mkdir(parents=True, exist_ok=True)
                        height, width = frame.shape[:2]
                        writer = cv2.VideoWriter(
                            str(overlay_path),
                            cv2.VideoWriter.fourcc(*"mp4v"),
                            overlay_fps,
                            (width, height),
                        )
                        if not writer.isOpened():
                            raise ValueError(f"Could not write overlay video: {overlay_path}")
                    states_by_slot = {
                        state.slot_id: state for state in self.parking_service.list_states()
                    }
                    writer.write(
                        self.overlay_renderer.render(
                            frame,
                            frame_slots,
                            states_by_slot,
                            detections=self._overlay_detections(detections),
                        )
                    )
                frames_processed += 1
        finally:
            if writer is not None:
                writer.release()
            capture.release()
        return VideoAnalysisResponse(
            video_id=video_path.name,
            frames_read=frames_read,
            frames_processed=frames_processed,
            detections=detection_count,
            events=events,
            overlay_uri=self._artifact_uri(overlay_path) if overlay_path is not None else None,
            trace_id=trace_id,
        )

    def illegal_parking(
        self,
        camera_id: str,
        detections: list[VehicleDetection],
        slots: list[ParkingSlot] | None = None,
    ) -> list[IllegalParkingEvent]:
        slots = slots or self._candidate_slots_for_camera(camera_id)
        if not slots:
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
                    camera_id=camera_id,
                    class_name=detection.class_name,
                    confidence=detection.confidence,
                    bbox=BoundingBox(**detection.bbox.model_dump()),
                    reason="Vehicle centroid is outside every mapped parking polygon.",
                    observed_at=datetime.now(timezone.utc),
                )
            )
        return events

    def _fusion_detections(
        self,
        detections: list[VehicleDetection],
        frame: np.ndarray,
        occupancy_mask: np.ndarray,
        slots: list[ParkingSlot],
    ) -> list[VehicleDetection] | None:
        if detections:
            if self._detector_under_covers_edge_occupied_slots(
                detections,
                frame,
                occupancy_mask,
                slots,
            ):
                return None
            return detections
        if self.detector.load_error is None:
            if self._edge_fallback_is_more_reliable(frame, occupancy_mask, slots):
                return None
            return detections
        return None

    def _analyze_pklot_annotation_image(
        self,
        annotation: PKLotAnnotation | None,
        frame: np.ndarray,
        camera_id: str,
        frame_slots: list[ParkingSlot],
        detections: list[VehicleDetection],
        source_path: Path,
        trace_id: str,
    ) -> ImageAnalysisResponse | None:
        if annotation is None:
            return None

        slots_by_id = {slot.id: slot for slot in frame_slots}
        annotation_ids = {f"{annotation.lot_id}-{space.id}" for space in annotation.spaces}
        if not annotation_ids.issubset(slots_by_id):
            logger.info(
                "PKLot XML %s does not match the active layout for %s; using vision fusion.",
                annotation.xml_path,
                camera_id,
            )
            return None

        observations = []
        for space in annotation.spaces:
            slot_id = f"{annotation.lot_id}-{space.id}"
            if space.occupied is True:
                occupancy_score = 0.95
                quality_score = 1.0
            elif space.occupied is False:
                occupancy_score = 0.05
                quality_score = 1.0
            else:
                occupancy_score = 0.5
                quality_score = 0.0
            observations.append(
                SlotObservationInput(
                    slot_id=slot_id,
                    occupancy_score=occupancy_score,
                    quality_score=quality_score,
                    fusion_source="edge_only",
                )
            )

        model_version = f"pklot-xml:{annotation.xml_path.name}"
        supplemental_slots = [slot for slot in frame_slots if slot.id not in annotation_ids]
        if supplemental_slots:
            mask = self.frame_analyzer.parking_occupancy_mask(frame)
            fusion_detections = self._fusion_detections(
                detections,
                frame,
                mask,
                supplemental_slots,
            )
            supplemental_scores = self.frame_analyzer.score_slots(
                frame,
                mask,
                supplemental_slots,
                normalize=True,
                detections=fusion_detections,
            )
            observations.extend(
                SlotObservationInput(
                    slot_id=score.slot_id,
                    occupancy_score=score.occupancy_score,
                    quality_score=score.quality_score,
                    edge_score=score.edge_score,
                    detection_overlap=score.detection_overlap,
                    detection_confidence=score.detection_confidence,
                    fusion_source=score.fusion_source,
                )
                for score in supplemental_scores
            )
            model_version = (
                f"{model_version}+visible-layout-vision-v5:"
                f"{self._fusion_model_version(fusion_detections)}"
            )

        observation_response = self.parking_service.process_observations(
            ObservationBatchRequest(
                camera_id=camera_id,
                frame_id=source_path.name,
                model_version=model_version,
                observations=observations,
            )
        )
        matched_slots = [
            slots_by_id[slot.id]
            for slot in frame_slots
            if slot.id in slots_by_id
        ]
        illegal = self.illegal_parking(
            camera_id=camera_id,
            detections=detections,
            slots=matched_slots,
        )
        height, width = frame.shape[:2]
        overlay_uri = self._write_image_overlay(
            frame=frame,
            slots=matched_slots,
            states=observation_response.states,
            detections=detections,
            source_path=source_path,
        )
        return ImageAnalysisResponse(
            image_id=source_path.name,
            width=width,
            height=height,
            detections=detections,
            slot_states=observation_response.states,
            illegal_parking=illegal,
            overlay_uri=overlay_uri,
            trace_id=trace_id,
        )

    def _pklot_annotation_for_image(
        self,
        image_path: Path,
        source_filename: str | None = None,
    ) -> PKLotAnnotation | None:
        direct_xml = image_path.with_suffix(".xml")
        if direct_xml.exists():
            return parse_pklot_xml(direct_xml, image_path=image_path)

        source_stem = Path(source_filename).stem if source_filename else None
        if not source_stem:
            return None

        dataset_dir = Path(settings.pklot_dataset_dir)
        if not dataset_dir.exists():
            return None

        matches = sorted(dataset_dir.rglob(f"{source_stem}.xml"))
        if not matches:
            return None
        return parse_pklot_xml(matches[0], image_path=image_path)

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
        edge_scores = self.frame_analyzer.score_slots(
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

    def _detector_under_covers_edge_occupied_slots(
        self,
        detections: list[VehicleDetection],
        frame: np.ndarray,
        occupancy_mask: np.ndarray,
        slots: list[ParkingSlot],
    ) -> bool:
        edge_scores = self.frame_analyzer.score_slots(
            frame,
            occupancy_mask,
            slots,
            normalize=True,
            detections=None,
        )
        likely_occupied_slot_ids = {
            score.slot_id
            for score in edge_scores
            if score.occupancy_score >= settings.occupancy_enter_threshold
        }
        likely_fraction = len(likely_occupied_slot_ids) / max(len(edge_scores), 1)
        if likely_fraction < settings.ai_empty_detector_edge_fallback_fraction:
            return False

        detection_masks = self.frame_analyzer._detection_masks(  # noqa: SLF001
            occupancy_mask.shape,
            detections,
        )
        matched_slot_ids = set()
        for slot in slots:
            if slot.id not in likely_occupied_slot_ids:
                continue
            slot_mask = self.frame_analyzer._slot_mask(occupancy_mask.shape, slot)  # noqa: SLF001
            slot_pixels = int(cv2.countNonZero(slot_mask))
            match = self.frame_analyzer._best_detection_match(  # noqa: SLF001
                slot,
                slot_mask,
                slot_pixels,
                detection_masks,
            )
            if (
                match.slot_coverage >= settings.ai_free_overlap_threshold
                and (
                    match.center_inside_slot
                    or match.slot_coverage >= settings.ai_occupied_overlap_threshold * 0.5
                )
            ):
                matched_slot_ids.add(slot.id)
        coverage_ratio = len(matched_slot_ids) / max(len(likely_occupied_slot_ids), 1)
        return coverage_ratio < settings.ai_detector_slot_coverage_fallback_ratio

    def _slots_for_frame(
        self,
        camera_id: str,
        slots: list[ParkingSlot],
        frame: np.ndarray,
    ) -> list[ParkingSlot]:
        height, width = frame.shape[:2]
        camera = self.repository.cameras.get(camera_id)
        return scale_slots_to_frame(slots, camera, frame_width=width, frame_height=height)

    def _candidate_slots_for_camera(self, camera_id: str) -> list[ParkingSlot]:
        camera = self.repository.cameras.get(camera_id)
        if camera is None:
            return self.parking_service.list_slots()
        return self.parking_service.list_slots(site_id=camera.site_id)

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
                "bbox": (detection.bbox.x1, detection.bbox.y1, detection.bbox.x2, detection.bbox.y2),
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
