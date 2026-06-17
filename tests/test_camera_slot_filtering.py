from typing import Any

import pytest

from app.models import Camera, ParkingSlot, Point, Polygon
from app.repository import ParkingRepository
from app.services.parking import ParkingService
from app.vision.video_processor import VideoProcessor


def make_slot(slot_id: str, site_id: str) -> ParkingSlot:
    return ParkingSlot(
        id=slot_id,
        site_id=site_id,
        zone_id="zone-a",
        polygon=Polygon(
            points=[
                Point(x=0, y=0),
                Point(x=10, y=0),
                Point(x=10, y=20),
                Point(x=0, y=20),
            ]
        ),
        layout_version="layout-v1",
    )


def test_video_processor_filters_slots_to_camera_site() -> None:
    repository = ParkingRepository()
    repository.upsert_camera(Camera(id="cam-a", name="Camera A", site_id="site-a", stream_uri=None))
    repository.upsert_camera(Camera(id="cam-b", name="Camera B", site_id="site-b", stream_uri=None))
    repository.upsert_slot(make_slot("A-001", "site-a"))
    repository.upsert_slot(make_slot("B-001", "site-b"))

    processor = VideoProcessor(ParkingService(repository))

    camera_slots = processor._candidate_slots_for_camera("cam-b")

    assert [slot.id for slot in camera_slots] == ["B-001"]


def test_two_cameras_at_one_site_do_not_share_calibration() -> None:
    from fastapi.testclient import TestClient

    from app.main import create_app

    app = create_app(seed=False)
    api = TestClient(app)
    for camera_id in ("north", "south"):
        assert (
            api.post(
                "/cameras", json={"id": camera_id, "name": camera_id, "site_id": "site"}
            ).status_code
            == 201
        )
    slot = make_slot("slot-n", "site").model_dump(mode="json")
    assert api.post("/slots", json=slot).status_code == 422
    slot["camera_id"] = "north"
    assert api.post("/slots", json=slot).status_code == 201
    assert api.get("/slots?camera_id=north").json() == [slot]
    assert api.get("/slots?camera_id=south").json() == []
    assert api.get("/slots?camera_id=other").status_code == 404
    assert app.state.context.vision._candidate_slots_for_camera("south") == []
    request: dict[str, Any] = {
        "camera_id": "south",
        "observations": [{"slot_id": "slot-n", "occupancy_score": 1, "quality_score": 1}],
    }
    assert api.post("/observations", json=request).status_code == 422
    assert api.get("/slots/states").json() == []
    request["camera_id"] = "north"
    assert api.post("/observations", json=request).status_code == 200
    assert api.get("/slots/states").json()[0]["state"] == "occupied"
    slot["layout_version"] = "layout-v2"
    assert api.post("/slots", json=slot).status_code == 201
    assert api.get("/slots/states").json() == []
    assert api.get("/analytics/utilization").json()["unknown_slots"] == 1
    request["observations"][0]["occupancy_score"] = 0
    assert api.post("/observations", json=request).json()["events"] == []


def test_local_reference_labels_are_not_seeded_in_production(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.config import settings
    from app.models import OccupancyState

    monkeypatch.setattr(settings, "app_env", "production")
    repo = ParkingRepository()
    repo.load_reference_layout()
    assert repo.slots
    assert all(slot.camera_id == settings.default_camera_id for slot in repo.slots.values())
    assert all(state.state == OccupancyState.unknown for state in repo.occupancy.values())
    assert all(state.confidence == 0 for state in repo.occupancy.values())


def test_batch_client_loads_the_remote_camera_and_its_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from scripts.process_video import load_camera_layout

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/cameras/north":
            return httpx.Response(
                200,
                json={
                    "id": "north",
                    "name": "North",
                    "site_id": "s",
                    "frame_width": 720,
                    "frame_height": 480,
                },
            )
        assert request.url.path == "/api/slots"
        assert request.url.params["camera_id"] == "north"
        return httpx.Response(200, json=[make_slot("a", "s").model_dump(mode="json")])

    client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kwargs: client(transport=httpx.MockTransport(handler), **kwargs)
    )
    repository = ParkingRepository()
    load_camera_layout(repository, "http://testserver/api", "north")
    assert repository.cameras["north"].frame_height == 480
    assert repository.slots["a"].camera_id == "north"


@pytest.mark.parametrize(
    "change",
    [
        {"frame_width": 1920, "frame_height": 1080},
        {"calibration_version": "v2"},
        {"enabled": False},
        {"stream_uri": "file://second.mp4"},
        {"site_id": "relocated"},
    ],
)
def test_camera_reconfiguration_invalidates_stale_evidence(change: dict[str, Any]) -> None:
    from app.models import CameraCreate, ObservationBatchRequest, SlotObservationInput

    service = ParkingService(ParkingRepository())
    camera = CameraCreate(id="north", name="North", site_id="parking", stream_uri="file://a.mp4")
    service.create_camera(camera)
    service.repository.upsert_slot(make_slot("bay", "parking"))
    service.process_observations(
        ObservationBatchRequest(
            camera_id=camera.id,
            observations=[
                SlotObservationInput(slot_id="bay", occupancy_score=1.0, quality_score=1.0)
            ],
        )
    )
    service.create_camera(camera.model_copy(update={"name": "Display change"}))
    assert len(service.list_states()) == 1
    service.create_camera(camera.model_copy(update=change))
    assert service.list_states() == []
    assert service.repository.camera_health[camera.id].status == "down"
    assert service.event_snapshot() == []
