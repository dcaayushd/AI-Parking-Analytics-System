from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from app.config import settings
from app.models import (
    Camera,
    CameraCreate,
    CameraHealth,
    EventFeedback,
    EventFeedbackRequest,
    ObservationBatchRequest,
    ObservationBatchResponse,
    OccupancyState,
    ParkingEvent,
    ParkingSlot,
    ParkingSlotCreate,
    ParkingSlotView,
    SlotObservationInput,
    SlotOccupancy,
    TopDownLotView,
)
from app.repository import ParkingRepository
from app.vision.occupancy import OccupancyEngine, SlotObservation, SlotState


STATE_MAP = {
    SlotState.free: OccupancyState.free,
    SlotState.maybe_free: OccupancyState.unknown,
    SlotState.occupied: OccupancyState.occupied,
    SlotState.maybe_occupied: OccupancyState.unknown,
    SlotState.unknown: OccupancyState.unknown,
}


class InvalidObservation(ValueError):
    """A known camera or slot received inconsistent frame data."""


class StaleFrame(InvalidObservation):
    """A newer observation or a calibration edit superseded an in-flight frame."""


@dataclass(frozen=True)
class CameraLayout:
    camera: Camera
    slots: tuple[ParkingSlot, ...]


class ParkingService:
    def __init__(
        self,
        repository: ParkingRepository,
        occupancy_engine: OccupancyEngine | None = None,
    ) -> None:
        self.repository = repository
        self._lock = repository.lock
        self._last_confirmed: dict[str, OccupancyState] = {}
        self.occupancy_engine = occupancy_engine or OccupancyEngine(
            enter_threshold=settings.occupancy_enter_threshold,
            exit_threshold=settings.occupancy_exit_threshold,
        )

    def create_camera(self, request: CameraCreate) -> Camera:
        camera = Camera(**request.model_dump())
        with self._lock:
            previous = self.repository.cameras.get(camera.id)
            if previous is not None and "stream_uri" not in request.model_fields_set:
                camera.stream_uri = previous.stream_uri
            if previous is not None and (
                previous.site_id != camera.site_id
                or previous.stream_uri != camera.stream_uri
                or previous.enabled != camera.enabled
                or previous.calibration_version != camera.calibration_version
                or previous.frame_width != camera.frame_width
                or previous.frame_height != camera.frame_height
            ):
                for slot in self.repository.slots.values():
                    if self._belongs_to_camera(slot, previous):
                        self._reset_slot(slot.id)
                self.repository.camera_health.pop(camera.id, None)
            return self.repository.upsert_camera(camera)

    def _reset_slot(self, slot_id: str) -> None:
        self.repository.occupancy.pop(slot_id, None)
        self.occupancy_engine.reset(slot_id)
        self._last_confirmed.pop(slot_id, None)

    def create_slot(self, request: ParkingSlotCreate) -> ParkingSlot:
        slot = ParkingSlot(**request.model_dump())
        with self._lock:
            candidates = [
                c.id for c in self.repository.cameras.values() if c.site_id == slot.site_id
            ]
            if slot.camera_id is not None and slot.camera_id not in candidates:
                raise ValueError("Slot camera must be registered at this site.")
            if slot.camera_id is None and len(candidates) > 1:
                raise ValueError("Choose a camera for this multi-camera site.")
            previous = self.repository.slots.get(slot.id)
            saved = self.repository.upsert_slot(slot)
            if previous is not None and (
                previous.layout_version != saved.layout_version
                or previous.camera_id != saved.camera_id
                or previous.active != saved.active
                or previous.polygon != saved.polygon
                or previous.site_id != saved.site_id
            ):
                self._reset_slot(saved.id)
            return saved

    def camera_layout(self, camera_id: str) -> CameraLayout:
        """Snapshot the calibration without holding a lock during inference."""
        with self._lock:
            camera = self.repository.cameras.get(camera_id)
            if camera is None:
                raise ValueError(f"Unknown camera: {camera_id}")
            if not camera.enabled:
                raise InvalidObservation(f"Disabled camera: {camera_id}")
            return CameraLayout(camera=camera, slots=tuple(self.list_slots(camera_id=camera_id)))

    def list_cameras(self, site_id: str | None = None) -> list[Camera]:
        with self._lock:
            cameras = list(self.repository.cameras.values())
        if site_id is not None:
            cameras = [camera for camera in cameras if camera.site_id == site_id]
        return sorted(cameras, key=lambda camera: camera.id)

    def list_slots(
        self,
        site_id: str | None = None,
        zone_id: str | None = None,
        state: OccupancyState | None = None,
        include_inactive: bool = False,
        camera_id: str | None = None,
    ) -> list[ParkingSlot]:
        with self._lock:
            camera = self.repository.cameras.get(camera_id) if camera_id is not None else None
            if camera_id is not None and camera is None:
                raise ValueError(f"Unknown camera: {camera_id}")
            slots = []
            for slot in self.repository.slots.values():
                if not include_inactive and not slot.active:
                    continue
                if site_id is not None and slot.site_id != site_id:
                    continue
                if zone_id is not None and slot.zone_id != zone_id:
                    continue
                if camera is not None and not self._belongs_to_camera(slot, camera):
                    continue
                if state is not None:
                    current = self.repository.occupancy.get(slot.id)
                    if (current.state if current else OccupancyState.unknown) != state:
                        continue
                slots.append(slot)
        return sorted(slots, key=lambda slot: slot.id)

    def _belongs_to_camera(self, slot: ParkingSlot, camera: Camera) -> bool:
        if slot.site_id != camera.site_id:
            return False
        if slot.camera_id is not None:
            return slot.camera_id == camera.id
        # A legacy slot may have been created before its camera.
        return sum(c.site_id == slot.site_id for c in self.repository.cameras.values()) == 1

    def list_states(self, site_id: str | None = None) -> list[SlotOccupancy]:
        states = [state for _, state in self.repository.slot_snapshot(site_id) if state is not None]
        return sorted(states, key=lambda state: state.slot_id)

    def top_down_view(self, site_id: str | None = None) -> TopDownLotView:
        with self._lock:
            snapshot = self.repository.slot_snapshot(site_id)
            cameras = self.list_cameras(site_id=site_id)
        views: list[ParkingSlotView] = []
        max_x = 1.0
        max_y = 1.0
        primary_camera = cameras[0] if cameras else None
        for slot, state in sorted(snapshot, key=lambda item: item[0].id):
            for point in slot.polygon.points:
                max_x = max(max_x, point.x)
                max_y = max(max_y, point.y)
            views.append(
                ParkingSlotView(
                    slot_id=slot.id,
                    site_id=slot.site_id,
                    zone_id=slot.zone_id,
                    slot_type=slot.slot_type,
                    polygon=slot.polygon,
                    state=state.state if state else OccupancyState.unknown,
                    confidence=state.confidence if state else 0.0,
                    camera_id=state.camera_id if state else slot.camera_id,
                    layout_version=slot.layout_version,
                    observed_at=state.observed_at if state else None,
                )
            )
        width = (
            primary_camera.frame_width if primary_camera and primary_camera.frame_width else max_x
        )
        height = (
            primary_camera.frame_height if primary_camera and primary_camera.frame_height else max_y
        )
        reference_image_uri = primary_camera.reference_image_uri if primary_camera else None
        return TopDownLotView(
            site_id=site_id,
            width=width,
            height=height,
            reference_image_uri=reference_image_uri,
            slots=views,
        )

    def process_observations(
        self,
        request: ObservationBatchRequest,
        *,
        trace_id: str | None = None,
        is_reference: bool = False,
        expected_layout: CameraLayout | None = None,
    ) -> ObservationBatchResponse:
        # Capture workers and HTTP requests share one state machine. Validate
        # the whole frame before advancing any counters or saving any events.
        with self._lock:
            # Upserts replace whole models. Identity also detects edits that
            # reuse a layout version or change a polygon and then change it back.
            if expected_layout is not None and (
                self.repository.cameras.get(request.camera_id) is not expected_layout.camera
                or any(self.repository.slots.get(s.id) is not s for s in expected_layout.slots)
            ):
                raise StaleFrame("Camera calibration changed during inference.")
            self._validate_observations(request)
            return self._apply_observations(
                request, trace_id or f"trace-{uuid4().hex}", is_reference
            )

    def _validate_observations(self, request: ObservationBatchRequest) -> None:
        camera = self.repository.cameras.get(request.camera_id)
        if camera is None:
            raise ValueError(f"Unknown camera: {request.camera_id}")
        if not camera.enabled:
            raise InvalidObservation(f"Disabled camera: {camera.id}")
        seen: set[str] = set()
        for observation in request.observations:
            slot = self.repository.slots.get(observation.slot_id)
            if slot is None:
                raise ValueError(f"Unknown slot: {observation.slot_id}")
            if not slot.active or not self._belongs_to_camera(slot, camera):
                raise InvalidObservation(f"Slot unavailable for this camera: {slot.id}")
            if slot.id in seen:
                raise InvalidObservation(f"Duplicate observation in frame: {slot.id}")
            seen.add(slot.id)
            if request.layout_version is not None and request.layout_version != slot.layout_version:
                raise InvalidObservation(f"Layout version mismatch: {slot.id}")
            previous = self.repository.occupancy.get(slot.id)
            if (
                previous
                and not previous.is_reference
                and observation.observed_at is not None
                and observation.observed_at <= previous.observed_at
            ):
                raise StaleFrame(f"Stale observation: {slot.id}")

    def _apply_observations(
        self, request: ObservationBatchRequest, trace_id: str, is_reference: bool
    ) -> ObservationBatchResponse:
        model_version = request.model_version or settings.default_model_version
        states: list[SlotOccupancy] = []
        events: list[ParkingEvent] = []
        unknown_count = 0
        frame_time = datetime.now(timezone.utc)

        for observation in request.observations:
            slot = self.repository.slots[observation.slot_id]
            observed_at = observation.observed_at or frame_time
            previous_state = self.repository.occupancy.get(slot.id)
            # Manual simulator requests can operate on the displayed demo state.
            # Inference must start independently of any replayed reference labels.
            if previous_state is not None and (
                (previous_state.is_reference and observation.fusion_source is not None)
                or previous_state.camera_id != request.camera_id
                or previous_state.layout_version != slot.layout_version
            ):
                self.occupancy_engine.reset(slot.id)
                self._last_confirmed.pop(slot.id, None)
                previous_state = None
            state_record = self.occupancy_engine.update(
                SlotObservation(
                    slot_id=slot.id,
                    occupancy_score=observation.occupancy_score,
                    quality_score=observation.quality_score,
                    observed_at=observed_at,
                    confirmation_stream_id=observation.confirmation_stream_id,
                )
            )
            next_state = STATE_MAP[state_record.state]
            if next_state == OccupancyState.unknown:
                unknown_count += 1

            confidence = self._state_confidence(
                next_state=next_state,
                observation=observation,
            )
            state = SlotOccupancy(
                slot_id=slot.id,
                is_reference=is_reference,
                occupied_since=state_record.occupied_since
                if next_state == OccupancyState.occupied and not is_reference
                else None,
                state=next_state,
                confidence=confidence,
                camera_id=request.camera_id,
                layout_version=slot.layout_version,
                model_version=model_version,
                trace_id=trace_id,
                evidence_uri=observation.evidence_uri,
                observed_at=observed_at,
            )
            self.repository.save_state(state)
            states.append(state)
            if is_reference:
                self.occupancy_engine.reset(slot.id)
                self._last_confirmed.pop(slot.id, None)
                continue

            event = self._event_for_transition(
                previous=previous_state,
                current=state,
                frame_id=request.frame_id,
                observation=observation,
            )
            if next_state != OccupancyState.unknown:
                self._last_confirmed[slot.id] = next_state
            if event is not None:
                events.append(self.repository.save_event(event))

        self._update_camera_health(
            camera_id=request.camera_id,
            observations_count=len(request.observations),
            unknown_count=unknown_count,
            last_frame_at=max(state.observed_at for state in states),
            blur_score=request.blur_score,
            brightness_score=request.brightness_score,
        )
        return ObservationBatchResponse(
            camera_id=request.camera_id,
            frame_id=request.frame_id,
            states=states,
            events=events,
            trace_id=trace_id,
        )

    def event_snapshot(self) -> list[ParkingEvent]:
        with self._lock:
            return list(self.repository.events.values())

    def list_events(
        self,
        slot_id: str | None = None,
        event_type: str | None = None,
        limit: int = 100,
    ) -> list[ParkingEvent]:
        events = self.event_snapshot()
        if slot_id is not None:
            events = [event for event in events if event.slot_id == slot_id]
        if event_type is not None:
            events = [event for event in events if event.event_type == event_type]
        events = sorted(events, key=lambda event: event.occurred_at, reverse=True)
        return events[:limit]

    def add_feedback(self, event_id: str, request: EventFeedbackRequest) -> EventFeedback:
        if event_id not in self.repository.events:
            raise ValueError(f"Unknown event: {event_id}")
        feedback = EventFeedback(event_id=event_id, **request.model_dump())
        return self.repository.save_feedback(feedback)

    def _event_for_transition(
        self,
        previous: SlotOccupancy | None,
        current: SlotOccupancy,
        frame_id: str | None,
        observation: SlotObservationInput,
    ) -> ParkingEvent | None:
        previous_state = previous.state if previous is not None else OccupancyState.unknown
        if previous_state == current.state:
            return None

        event_type: Literal["arrival", "departure", "unknown"]
        if current.state == OccupancyState.unknown:
            event_type = "unknown"
            if previous_state in {OccupancyState.occupied, OccupancyState.free}:
                self._last_confirmed[current.slot_id] = previous_state
        else:
            # Crossing an uncertain interval must not invent a second arrival,
            # erase a departure, or count the first observation as a transition.
            if previous_state == OccupancyState.unknown:
                previous_state = self._last_confirmed.get(current.slot_id, previous_state)
            if current.state == OccupancyState.occupied and previous_state == OccupancyState.free:
                event_type = "arrival"
            elif current.state == OccupancyState.free and previous_state == OccupancyState.occupied:
                event_type = "departure"
            else:
                return None

        event_id = self.repository.next_event_id()
        return ParkingEvent(
            id=event_id,
            camera_id=current.camera_id,
            frame_id=frame_id,
            slot_id=current.slot_id,
            event_type=event_type,
            previous_state=previous_state,
            next_state=current.state,
            confidence=current.confidence,
            trace_id=current.trace_id,
            model_version=current.model_version,
            layout_version=current.layout_version,
            config_version=settings.vision_config_version,
            evidence=observation.model_copy(update={"observed_at": current.observed_at}),
            evidence_uri=observation.evidence_uri or f"/events/{event_id}#/evidence",
            occurred_at=current.observed_at,
        )

    def _state_confidence(
        self,
        next_state: OccupancyState,
        observation: SlotObservationInput,
    ) -> float:
        quality = min(max(observation.quality_score, 0.0), 1.0)
        occupancy_score = min(max(observation.occupancy_score, 0.0), 1.0)
        fusion_source = observation.fusion_source or "edge_only"
        if next_state == OccupancyState.unknown:
            return round(min(max(1.0 - quality, 0.35), 0.75), 4)
        if next_state == OccupancyState.occupied:
            evidence_confidence = occupancy_score
            if observation.detection_confidence is not None:
                evidence_confidence = max(evidence_confidence, observation.detection_confidence)
        else:
            evidence_confidence = 1.0 - occupancy_score
            if fusion_source == "ai_suppressed" and observation.detection_overlap is not None:
                evidence_confidence = max(evidence_confidence, 1.0 - observation.detection_overlap)

        confidence = evidence_confidence * 0.78 + quality * 0.22
        cap = 0.99
        if fusion_source == "edge_only":
            cap = 0.93
        elif fusion_source in {"ai_marginal", "texture_review"}:
            cap = 0.78
        elif next_state == OccupancyState.occupied and fusion_source == "ai_suppressed":
            cap = 0.55
        return round(min(max(confidence, 0.0), cap), 4)

    def mark_capture_failed(self, camera_id: str, trace_id: str | None, reason: str) -> None:
        """Withdraw just this worker's readings without inventing a new frame or exit."""
        with self._lock:
            health = self.repository.camera_health[camera_id]
            for state in self.repository.occupancy.values():
                if state.camera_id == camera_id and state.trace_id == trace_id:
                    self.repository.save_state(
                        state.model_copy(
                            update={
                                "state": OccupancyState.unknown,
                                "confidence": 0.0,
                                "occupied_since": None,
                            }
                        )
                    )
            self.repository.update_camera_health(
                health.model_copy(
                    update={
                        "status": "down",
                        "frame_rate": 0.0,
                        "reason": reason,
                        "unknown_state_rate": 1.0,
                    }
                )
            )

    def _update_camera_health(
        self,
        camera_id: str,
        observations_count: int,
        unknown_count: int,
        last_frame_at: datetime,
        blur_score: float | None,
        brightness_score: float | None,
    ) -> CameraHealth:
        unknown_rate = unknown_count / max(observations_count, 1)
        status: Literal["ok", "degraded", "down"] = "degraded" if unknown_rate > 0.35 else "ok"
        reason = "High unknown-state rate." if status == "degraded" else "Frames processed."
        previous = self.repository.camera_health.get(camera_id)
        interval = (
            (last_frame_at - previous.last_frame_at).total_seconds()
            if previous and previous.last_frame_at
            else 0.0
        )
        return self.repository.update_camera_health(
            CameraHealth(
                camera_id=camera_id,
                status=status,
                frame_rate=round(1.0 / interval, 4) if interval > 0 else 0.0,
                blur_score=blur_score if blur_score is not None else 0.0,
                brightness_score=brightness_score if brightness_score is not None else 0.0,
                unknown_state_rate=round(unknown_rate, 4),
                last_frame_at=last_frame_at,
                reason=reason,
            )
        )
