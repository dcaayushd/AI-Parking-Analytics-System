from __future__ import annotations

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


class ParkingService:
    def __init__(
        self,
        repository: ParkingRepository,
        occupancy_engine: OccupancyEngine | None = None,
    ) -> None:
        self.repository = repository
        self.occupancy_engine = occupancy_engine or OccupancyEngine(
            enter_threshold=settings.occupancy_enter_threshold,
            exit_threshold=settings.occupancy_exit_threshold,
        )

    def create_camera(self, request: CameraCreate) -> Camera:
        camera = Camera(**request.model_dump())
        return self.repository.upsert_camera(camera)

    def create_slot(self, request: ParkingSlotCreate) -> ParkingSlot:
        slot = ParkingSlot(**request.model_dump())
        return self.repository.upsert_slot(slot)

    def list_cameras(self, site_id: str | None = None) -> list[Camera]:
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
    ) -> list[ParkingSlot]:
        slots = list(self.repository.slots.values())
        if not include_inactive:
            slots = [slot for slot in slots if slot.active]
        if site_id is not None:
            slots = [slot for slot in slots if slot.site_id == site_id]
        if zone_id is not None:
            slots = [slot for slot in slots if slot.zone_id == zone_id]
        if state is not None:
            slots = [
                slot
                for slot in slots
                if self.repository.occupancy.get(slot.id)
                and self.repository.occupancy[slot.id].state == state
            ]
        return sorted(slots, key=lambda slot: slot.id)

    def list_states(self, site_id: str | None = None) -> list[SlotOccupancy]:
        states = list(self.repository.occupancy.values())
        active_slot_ids = {slot.id for slot in self.repository.slots.values() if slot.active}
        states = [state for state in states if state.slot_id in active_slot_ids]
        if site_id is not None:
            site_slots = {slot.id for slot in self.repository.slots.values() if slot.site_id == site_id}
            states = [state for state in states if state.slot_id in site_slots]
        return sorted(states, key=lambda state: state.slot_id)

    def top_down_view(self, site_id: str | None = None) -> TopDownLotView:
        slots = self.list_slots(site_id=site_id)
        views: list[ParkingSlotView] = []
        max_x = 1.0
        max_y = 1.0
        cameras = self.list_cameras(site_id=site_id)
        primary_camera = cameras[0] if cameras else None
        for slot in slots:
            for point in slot.polygon.points:
                max_x = max(max_x, point.x)
                max_y = max(max_y, point.y)
            state = self.repository.occupancy.get(slot.id)
            if state is None:
                continue
            views.append(
                ParkingSlotView(
                    slot_id=slot.id,
                    site_id=slot.site_id,
                    zone_id=slot.zone_id,
                    slot_type=slot.slot_type,
                    polygon=slot.polygon,
                    state=state.state,
                    confidence=state.confidence,
                    camera_id=state.camera_id,
                    layout_version=state.layout_version,
                    observed_at=state.observed_at,
                )
            )
        width = primary_camera.frame_width if primary_camera and primary_camera.frame_width else max_x
        height = primary_camera.frame_height if primary_camera and primary_camera.frame_height else max_y
        reference_image_uri = primary_camera.reference_image_uri if primary_camera else None
        return TopDownLotView(
            site_id=site_id,
            width=width,
            height=height,
            reference_image_uri=reference_image_uri,
            slots=views,
        )

    def process_observations(self, request: ObservationBatchRequest) -> ObservationBatchResponse:
        if request.camera_id not in self.repository.cameras:
            raise ValueError(f"Unknown camera: {request.camera_id}")

        trace_id = f"trace-{uuid4().hex}"
        model_version = request.model_version or settings.default_model_version
        states: list[SlotOccupancy] = []
        events: list[ParkingEvent] = []
        unknown_count = 0
        observed_times: list[datetime] = []

        for observation in request.observations:
            slot = self.repository.slots.get(observation.slot_id)
            if slot is None:
                raise ValueError(f"Unknown slot: {observation.slot_id}")
            if not slot.active:
                raise ValueError(f"Inactive slot: {observation.slot_id}")

            observed_at = observation.observed_at or datetime.now(timezone.utc)
            observed_times.append(observed_at)
            previous_state = self.repository.occupancy.get(slot.id)
            state_record = self.occupancy_engine.update(
                SlotObservation(
                    slot_id=slot.id,
                    occupancy_score=observation.occupancy_score,
                    quality_score=observation.quality_score,
                    observed_at=observed_at,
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
                state=next_state,
                confidence=confidence,
                camera_id=request.camera_id,
                layout_version=request.layout_version or slot.layout_version,
                model_version=model_version,
                trace_id=trace_id,
                evidence_uri=observation.evidence_uri,
                observed_at=observed_at,
            )
            self.repository.save_state(state)
            states.append(state)

            event = self._event_for_transition(
                previous=previous_state,
                current=state,
                trace_id=trace_id,
                evidence_uri=observation.evidence_uri,
            )
            if event is not None:
                events.append(self.repository.save_event(event))

        self._update_camera_health(
            camera_id=request.camera_id,
            observations_count=len(request.observations),
            unknown_count=unknown_count,
            last_frame_at=max(observed_times) if observed_times else None,
        )
        return ObservationBatchResponse(
            camera_id=request.camera_id,
            frame_id=request.frame_id,
            states=states,
            events=events,
            trace_id=trace_id,
        )

    def list_events(
        self,
        slot_id: str | None = None,
        event_type: str | None = None,
        limit: int = 100,
    ) -> list[ParkingEvent]:
        events = list(self.repository.events.values())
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
        trace_id: str,
        evidence_uri: str | None,
    ) -> ParkingEvent | None:
        previous_state = previous.state if previous is not None else OccupancyState.free
        if previous_state == current.state:
            return None

        event_type: str
        if current.state == OccupancyState.occupied and previous_state != OccupancyState.occupied:
            event_type = "arrival"
        elif current.state == OccupancyState.free and previous_state == OccupancyState.occupied:
            event_type = "departure"
        elif current.state == OccupancyState.unknown:
            event_type = "unknown"
        else:
            event_type = "dwell_update"

        return ParkingEvent(
            id=self.repository.next_event_id(),
            slot_id=current.slot_id,
            event_type=event_type,  # type: ignore[arg-type]
            previous_state=previous_state,
            next_state=current.state,
            confidence=current.confidence,
            trace_id=trace_id,
            evidence_uri=evidence_uri,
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
        elif fusion_source == "ai_marginal":
            cap = 0.78
        elif next_state == OccupancyState.occupied and fusion_source == "ai_suppressed":
            cap = 0.55
        return round(min(max(confidence, 0.0), cap), 4)

    def _update_camera_health(
        self,
        camera_id: str,
        observations_count: int,
        unknown_count: int,
        last_frame_at: datetime | None,
    ) -> CameraHealth:
        unknown_rate = unknown_count / max(observations_count, 1)
        status: Literal["ok", "degraded", "down"] = "degraded" if unknown_rate > 0.35 else "ok"
        reason = "High unknown-state rate." if status == "degraded" else "Frames processed."
        return self.repository.update_camera_health(
            CameraHealth(
                camera_id=camera_id,
                status=status,
                frame_rate=float(observations_count),
                blur_score=0.8,
                brightness_score=0.8,
                unknown_state_rate=round(unknown_rate, 4),
                last_frame_at=last_frame_at,
                reason=reason,
            )
        )
