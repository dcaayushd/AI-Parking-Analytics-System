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
    ParkingSlotCreate,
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


@pytest.mark.parametrize("interruption", ["blur", "uncertain", "reconnect"])
def test_departure_requires_consecutive_evidence_and_keeps_dwell(interruption: str) -> None:
    service = service_with_slots()
    analytics = AnalyticsService(service.repository)
    stream = "first"

    def sample(score: float, quality: float = 1.0) -> OccupancyState:
        request = batch(score, quality)
        request.observations[0].confirmation_stream_id = stream
        request.observations[0].fusion_source = "slot_classifier"
        return service.process_observations(request).states[0].state

    assert sample(0.01) == OccupancyState.free
    assert sample(0.99) == OccupancyState.unknown
    assert sample(0.99) == OccupancyState.occupied
    arrival = service.list_events(event_type="arrival")[0]
    assert sample(0.01) == OccupancyState.unknown
    if interruption == "reconnect":
        stream = "second"
    elif interruption == "blur":
        assert sample(0.01, 0.1) == OccupancyState.unknown
    else:
        assert sample(0.5) == OccupancyState.unknown
    assert sample(0.01) == OccupancyState.unknown
    sample(0.99)
    assert sample(0.99) == OccupancyState.occupied
    assert analytics.dwell()[0].since == arrival.occurred_at
    assert sample(0.01) == OccupancyState.unknown
    assert sample(0.01) == OccupancyState.free
    assert analytics.dwell()[0].since is None
    assert [e.event_type for e in service.event_snapshot() if e.event_type != "unknown"] == [
        "arrival",
        "departure",
    ]


def test_initial_occupancy_has_dwell_without_fabricating_an_arrival() -> None:
    service = service_with_slots()
    analytics = AnalyticsService(service.repository)
    first = batch(0.95)
    first.observations[0].observed_at = datetime.now(timezone.utc) - timedelta(minutes=3)
    service.process_observations(first)
    service.process_observations(batch(0.97))
    assert analytics.dwell()[0].since == first.observations[0].observed_at
    assert analytics.dwell()[0].dwell_seconds >= 180
    assert service.list_events() == []


def test_relocated_slot_cannot_inherit_an_old_dwell_session() -> None:
    service = service_with_slots()
    service.process_observations(batch(0.01))
    old = service.process_observations(batch(0.99)).events[0]
    replacement = ParkingSlotCreate(**service.list_slots()[0].model_dump())
    replacement.polygon.points[0].x = -1
    service.create_slot(replacement)
    first = batch(0.98)
    first.observations[0].observed_at = old.occurred_at + timedelta(minutes=1)
    service.process_observations(first)
    dwell = AnalyticsService(service.repository).dwell()[0]
    assert dwell.since == first.observations[0].observed_at
    assert dwell.dwell_seconds == 0


def test_unknown_slots_are_visible_and_use_the_same_capacity_across_endpoints() -> None:
    app = create_app(seed=False)
    service = service_with_slots(app.state.context.parking)
    api = TestClient(app)
    service.process_observations(batch(0.99))
    unknown = api.get("/slots?state=unknown").json()
    assert [s["id"] for s in unknown] == ["b"]
    views = api.get("/lot/topdown").json()["slots"]
    assert [s["state"] for s in views] == ["occupied", "unknown"]
    assert views[1]["observed_at"] is None
    assert views[1]["confidence"] == 0
    assert api.get("/analytics/utilization").json()["utilization_rate"] == 0.5
    assert api.get("/analytics/predictions/occupancy").json()["predicted_occupancy_rate"] == 0.5


def test_heatmap_groups_occupied_centroids_in_each_camera_coordinate_system() -> None:
    app = create_app(seed=False)
    service = service_with_slots(app.state.context.parking)
    api = TestClient(app)
    slot = service.list_slots()[0]
    for name, score in (("near", 0.98), ("far", 0.95), ("free", 0.01), ("unclear", 0.5)):
        new = ParkingSlotCreate(**slot.model_dump())
        new.id = name
        if name == "far":
            # Centroid (85, 45), even when the first vertex is in a different cell.
            new.polygon = Polygon(points=[Point(x=75, y=35), Point(x=105, y=35), Point(x=75, y=65)])
        service.create_slot(new)
        req = batch(score)
        req.observations[0].slot_id = name
        service.process_observations(req)
    service.process_observations(batch(0.99))
    service.process_observations(batch(0.99, camera="b"))

    cells = api.get("/analytics/heatmap").json()["cells"]
    assert cells == [
        {"camera_id": "a", "x": 0, "y": 0, "intensity": 2},
        {"camera_id": "a", "x": 80, "y": 0, "intensity": 1},
        {"camera_id": "b", "x": 0, "y": 0, "intensity": 1},
    ]
    assert api.get("/analytics/heatmap?camera_id=b").json()["cells"] == cells[2:]
    assert api.get("/analytics/heatmap?site_id=a").json()["cells"] == cells[:2]
    assert api.get("/analytics/heatmap?site_id=b&camera_id=a").json()["cells"] == []
    assert api.get("/analytics/heatmap?camera_id=missing").status_code == 404
    assert api.get("/analytics/heatmap?cell_size=0").status_code == 422
    assert api.get("/analytics/heatmap?cell_size=inf").status_code == 422
    finer = api.get("/analytics/heatmap?cell_size=20&site_id=a").json()["cells"]
    assert finer[1]["y"] == 40
    service.create_slot(ParkingSlotCreate(**{**slot.model_dump(), "active": False}))
    assert api.get("/analytics/heatmap").json()["cells"][0]["intensity"] == 1
