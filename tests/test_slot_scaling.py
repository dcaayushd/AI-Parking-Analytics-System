from app.models import Camera, ParkingSlot, Point, Polygon
from app.vision.slot_scaling import scale_slots_to_frame


def test_scale_slots_to_frame_preserves_ids_and_scales_polygon() -> None:
    slot = ParkingSlot(
        id="P-001",
        site_id="site-main",
        zone_id="west",
        polygon=Polygon(
            points=[
                Point(x=100, y=50),
                Point(x=200, y=50),
                Point(x=200, y=150),
                Point(x=100, y=150),
            ]
        ),
        layout_version="layout-v1",
    )
    camera = Camera(
        id="cam-1",
        name="Camera",
        site_id="site-main",
        frame_width=400,
        frame_height=200,
    )

    scaled = scale_slots_to_frame([slot], camera, frame_width=200, frame_height=100)

    assert scaled[0].id == "P-001"
    assert scaled[0].polygon.points[0].x == 50
    assert scaled[0].polygon.points[0].y == 25
    assert slot.polygon.points[0].x == 100
