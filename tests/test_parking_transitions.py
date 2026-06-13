from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import create_app
from app.models import (
    Camera,
    ObservationBatchRequest,
    OccupancyState,
    ParkingSlot,
    Point,
    Polygon,
    SlotObservationInput,
)
from app.repository import ParkingRepository
from app.services.analytics import AnalyticsService
from app.services.parking import ParkingService


def service_with_slots(service: ParkingService | None = None) -> ParkingService:
    service = service or ParkingService(ParkingRepository())
    repo = service.repository
    for name in ("a", "b"):
        repo.upsert_camera(Camera(id=name, site_id=name, name=name))
        repo.upsert_slot(
            ParkingSlot(
                id=name,
                site_id=name,
                zone_id="zone",
                layout_version="layout-2",
                polygon=Polygon(points=[Point(x=0, y=0), Point(x=1, y=0), Point(x=1, y=1)]),
            )
        )
    return service


def batch(score: float, quality: float = 1.0, camera: str = "a") -> ObservationBatchRequest:
    return ObservationBatchRequest(
        camera_id=camera,
        frame_id="frame-7",
        model_version="test-v1",
        observations=[
            SlotObservationInput(slot_id=camera, occupancy_score=score, quality_score=quality)
        ],
    )


def test_unknown_recovery_preserves_dwell_and_debounced_departure() -> None:
    service = service_with_slots()
    assert service.process_observations(batch(0.05)).events == []
    arrival = service.process_observations(batch(0.95)).events[0]
    assert arrival.event_type == "arrival"
    assert service.process_observations(batch(0.1, 0.0)).events[0].event_type == "unknown"
    assert service.process_observations(batch(0.95)).events == []
    assert AnalyticsService(service.repository).dwell()[0].since == arrival.occurred_at
    first = service.process_observations(batch(0.30))
    assert first.states[0].state == OccupancyState.unknown
    second = service.process_observations(batch(0.30))
    departure = second.events[0]
    assert departure.event_type == "departure"
    assert departure.previous_state == OccupancyState.occupied
    assert departure.next_state == OccupancyState.free
    assert departure.model_version == "test-v1"
    assert departure.layout_version == "layout-2"
    assert departure.config_version == settings.vision_config_version
    assert departure.frame_id == "frame-7"
    assert departure.camera_id == "a"
    assert departure.trace_id == second.trace_id == second.states[0].trace_id
    assert departure.occurred_at == departure.evidence.observed_at
    assert departure.evidence.occupancy_score == 0.30
    assert departure.evidence_uri == f"/events/{departure.id}#/evidence"


@pytest.mark.parametrize("invalid", ["a", "b", "missing"])
def test_invalid_batches_do_not_advance_debounce_or_partial_state(invalid: str) -> None:
    service = service_with_slots()
    before = service.process_observations(batch(0.05))
    request = batch(0.75)
    request.observations.extend(batch(0.75, camera=invalid).observations)
    with pytest.raises(ValueError):
        service.process_observations(request)
    assert service.list_states() == before.states
    assert service.list_events() == []
    assert service.process_observations(batch(0.75)).states[0].state == OccupancyState.unknown


def test_timestamps_reject_replays_and_measure_frame_rate() -> None:
    service = service_with_slots()
    request = batch(0.05)
    time = datetime(2020, 4, 3, tzinfo=timezone.utc)
    request.observations[0].observed_at = time
    service.process_observations(request)
    request.observations[0].occupancy_score = 0.99
    request.observations[0].evidence_uri = "s3://example/image.jpg"
    with pytest.raises(ValueError, match="Stale"):
        service.process_observations(request)
    assert service.list_events() == []
    request.observations[0].observed_at = time + timedelta(milliseconds=200)
    request.blur_score = 0.7
    request.brightness_score = 0.9
    result = service.process_observations(request)
    assert result.events[0].evidence_uri == "s3://example/image.jpg"
    health = service.repository.camera_health["a"]
    assert health.frame_rate == 5.0
    assert health.blur_score == 0.7
    assert health.brightness_score == 0.9


def test_camera_filtered_totals_include_events_before_last_page() -> None:
    app = create_app(seed=False)
    service = service_with_slots(app.state.context.parking)
    api = TestClient(app)
    for camera in ("a", "b"):
        service.process_observations(batch(0.0, camera=camera))
        service.process_observations(batch(1.0, camera=camera))
    for _ in range(251):
        service.process_observations(batch(0.0, camera="b"))
        service.process_observations(batch(1.0, camera="b"))
    assert api.get("/analytics/entry-exit?camera_id=a").json() == {
        "camera_id": "a",
        "entries": 1,
        "exits": 0,
        "net_count": 1,
    }
    assert api.get("/analytics/entry-exit").json()["entries"] == 253
    event = api.get("/events/evt-000001").json()
    assert event["evidence"]["slot_id"] == "a"
    assert event["camera_id"] == "a"
    bad = batch(1.0)
    bad.layout_version = "wrong"
    assert api.post("/observations", json=bad.model_dump(mode="json")).status_code == 422


def test_slots_without_observations_are_unknown_in_utilization() -> None:
    service = service_with_slots()
    service.process_observations(batch(1.0))
    totals = AnalyticsService(service.repository).utilization()
    assert totals.occupied_slots == 1
    assert totals.unknown_slots == 1
    assert totals.free_slots == 0


@pytest.mark.parametrize("reference_score", [0.95, 0.05])
def test_reference_labels_never_prime_inference_streaks_or_counts(reference_score: float) -> None:
    service = service_with_slots()
    reference = batch(reference_score)
    reference.observations[0].fusion_source = "pklot_label"
    seed = service.process_observations(reference, is_reference=True)
    assert seed.states[0].is_reference
    real = batch(0.70)
    real.observations[0].fusion_source = "edge_only"
    inferred = service.process_observations(real)
    assert not inferred.states[0].is_reference
    assert inferred.states[0].state == OccupancyState.occupied
    assert service.list_events() == []
