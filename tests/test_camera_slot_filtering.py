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
    repository.upsert_camera(
        Camera(id="cam-a", name="Camera A", site_id="site-a", stream_uri=None)
    )
    repository.upsert_camera(
        Camera(id="cam-b", name="Camera B", site_id="site-b", stream_uri=None)
    )
    repository.upsert_slot(make_slot("A-001", "site-a"))
    repository.upsert_slot(make_slot("B-001", "site-b"))

    processor = VideoProcessor(ParkingService(repository))

    camera_slots = processor._candidate_slots_for_camera("cam-b")

    assert [slot.id for slot in camera_slots] == ["B-001"]
