from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Literal

from app.config import settings
from app.models import (
    Camera,
    CameraHealth,
    EventFeedback,
    OccupancyState,
    ParkingEvent,
    ParkingSlot,
    Point,
    Polygon,
    SlotOccupancy,
)


class ParkingRepository:
    """In-memory repository for a production-shaped local runtime.

    The service layer depends on this small interface so replacing it with Postgres/Redis later
    does not require rewriting API handlers.
    """

    def __init__(self) -> None:
        self.lock = RLock()
        self.cameras: dict[str, Camera] = {}
        self.camera_health: dict[str, CameraHealth] = {}
        self.slots: dict[str, ParkingSlot] = {}
        self.occupancy: dict[str, SlotOccupancy] = {}
        self.events: dict[str, ParkingEvent] = {}
        self.feedback: list[EventFeedback] = []
        self._event_sequence = 0

    def slot_snapshot(
        self, site_id: str | None = None
    ) -> list[tuple[ParkingSlot, SlotOccupancy | None]]:
        """Read the active layout and its latest observations as one frame."""
        with self.lock:
            return [
                (slot, self.occupancy.get(slot.id))
                for slot in self.slots.values()
                if slot.active and (site_id is None or slot.site_id == site_id)
            ]

    def next_event_id(self) -> str:
        self._event_sequence += 1
        return f"evt-{self._event_sequence:06d}"

    def load_reference_layout(self) -> None:
        if self.cameras or self.slots:
            return
        layout_path = Path(settings.bootstrap_layout_path)
        if layout_path.exists():
            self.load_layout_file(layout_path)
            return

        self._load_builtin_reference_layout()

    def load_layout_file(self, layout_path: Path) -> None:
        payload = json.loads(layout_path.read_text(encoding="utf-8"))
        camera = Camera(**payload["camera"])
        # Dataset labels are fixtures for the local reference demo only.
        use_labels = settings.app_env == "local" and not settings.slot_classifier_path
        labels = payload.get("labels", {}) if use_labels else {}
        self.upsert_camera(camera)
        observed_at = datetime.now(timezone.utc)
        unknown_count = 0
        active_slots = 0
        slots = [ParkingSlot(**slot_payload) for slot_payload in payload["slots"]]
        from app.vision.pklot import augment_visible_pklot_slots

        slots = augment_visible_pklot_slots(camera, slots)

        for slot in slots:
            slot.camera_id = camera.id
            state = OccupancyState(labels.get(slot.id, OccupancyState.unknown.value))
            if slot.active:
                active_slots += 1
            if slot.active and state == OccupancyState.unknown:
                unknown_count += 1
            self.upsert_slot(slot)
            self.occupancy[slot.id] = SlotOccupancy(
                slot_id=slot.id,
                state=state,
                confidence=0.0 if state == OccupancyState.unknown else 1.0,
                camera_id=camera.id,
                layout_version=slot.layout_version,
                model_version="bootstrap",
                trace_id="bootstrap",
                is_reference=True,
                observed_at=observed_at,
            )
        unknown_rate = unknown_count / max(active_slots, 1)
        status: Literal["ok", "degraded"] = "degraded" if unknown_rate > 0.35 else "ok"
        reason = (
            "Bootstrapped from layout with high unknown-state rate."
            if status == "degraded"
            else "Bootstrapped from calibrated layout."
        )
        self.update_camera_health(
            CameraHealth(
                camera_id=camera.id,
                status=status,
                frame_rate=0.0,
                blur_score=1.0,
                brightness_score=1.0,
                unknown_state_rate=round(unknown_rate, 4),
                last_frame_at=observed_at,
                reason=reason,
            )
        )

    def _load_builtin_reference_layout(self) -> None:
        camera = Camera(
            id=settings.default_camera_id,
            name="Default Parking Camera",
            site_id=settings.default_site_id,
            stream_uri="rtsp://replace-with-camera-stream/primary",
            calibration_version=settings.default_layout_version,
        )
        self.upsert_camera(camera)

        slots = [
            ParkingSlot(
                id="A-001",
                site_id=settings.default_site_id,
                zone_id="north-row",
                polygon=Polygon(
                    points=[
                        Point(x=0, y=0),
                        Point(x=96, y=0),
                        Point(x=96, y=176),
                        Point(x=0, y=176),
                    ]
                ),
                layout_version=settings.default_layout_version,
            ),
            ParkingSlot(
                id="A-002",
                site_id=settings.default_site_id,
                zone_id="north-row",
                polygon=Polygon(
                    points=[
                        Point(x=112, y=0),
                        Point(x=208, y=0),
                        Point(x=208, y=176),
                        Point(x=112, y=176),
                    ]
                ),
                layout_version=settings.default_layout_version,
            ),
            ParkingSlot(
                id="A-003",
                site_id=settings.default_site_id,
                zone_id="north-row",
                polygon=Polygon(
                    points=[
                        Point(x=224, y=0),
                        Point(x=320, y=0),
                        Point(x=320, y=176),
                        Point(x=224, y=176),
                    ]
                ),
                layout_version=settings.default_layout_version,
            ),
            ParkingSlot(
                id="B-001",
                site_id=settings.default_site_id,
                zone_id="south-row",
                polygon=Polygon(
                    points=[
                        Point(x=0, y=248),
                        Point(x=96, y=248),
                        Point(x=96, y=424),
                        Point(x=0, y=424),
                    ]
                ),
                layout_version=settings.default_layout_version,
            ),
            ParkingSlot(
                id="B-002",
                site_id=settings.default_site_id,
                zone_id="south-row",
                polygon=Polygon(
                    points=[
                        Point(x=112, y=248),
                        Point(x=208, y=248),
                        Point(x=208, y=424),
                        Point(x=112, y=424),
                    ]
                ),
                layout_version=settings.default_layout_version,
            ),
            ParkingSlot(
                id="EV-001",
                site_id=settings.default_site_id,
                zone_id="ev-row",
                polygon=Polygon(
                    points=[
                        Point(x=224, y=248),
                        Point(x=344, y=248),
                        Point(x=344, y=436),
                        Point(x=224, y=436),
                    ]
                ),
                slot_type="ev",
                layout_version=settings.default_layout_version,
            ),
        ]
        for slot in slots:
            self.upsert_slot(slot)
            self.occupancy[slot.id] = SlotOccupancy(
                slot_id=slot.id,
                state=OccupancyState.unknown,
                confidence=0.0,
                camera_id=camera.id,
                layout_version=slot.layout_version,
                model_version="bootstrap",
                trace_id="bootstrap",
                is_reference=True,
                observed_at=datetime.now(timezone.utc),
            )

    def upsert_camera(self, camera: Camera) -> Camera:
        self.cameras[camera.id] = camera
        self.camera_health.setdefault(
            camera.id,
            CameraHealth(
                camera_id=camera.id,
                status="down",
                frame_rate=0.0,
                blur_score=0.0,
                brightness_score=0.0,
                unknown_state_rate=0.0,
            ),
        )
        return camera

    def upsert_slot(self, slot: ParkingSlot) -> ParkingSlot:
        if slot.camera_id is None:
            # Preserve legacy single-camera layouts without letting a newly
            # registered second camera inherit the first camera's polygons.
            candidates = [cam.id for cam in self.cameras.values() if cam.site_id == slot.site_id]
            if len(candidates) == 1:
                slot = slot.model_copy(update={"camera_id": candidates[0]})
        self.slots[slot.id] = slot
        return slot

    def save_state(self, state: SlotOccupancy) -> SlotOccupancy:
        self.occupancy[state.slot_id] = state
        return state

    def save_event(self, event: ParkingEvent) -> ParkingEvent:
        self.events[event.id] = event
        return event

    def save_feedback(self, feedback: EventFeedback) -> EventFeedback:
        self.feedback.append(feedback)
        return feedback

    def update_camera_health(self, health: CameraHealth) -> CameraHealth:
        self.camera_health[health.camera_id] = health
        return health
