from __future__ import annotations

from collections.abc import Sequence

from app.models import Camera, ParkingSlot, Point, Polygon


def scale_slots_to_frame(
    slots: Sequence[ParkingSlot],
    camera: Camera | None,
    frame_width: int,
    frame_height: int,
) -> list[ParkingSlot]:
    """Map calibrated slot polygons into the current frame coordinate system."""
    if camera is None or not camera.frame_width or not camera.frame_height:
        return list(slots)

    if frame_width <= 0 or frame_height <= 0:
        return list(slots)

    scale_x = frame_width / camera.frame_width
    scale_y = frame_height / camera.frame_height
    if abs(scale_x - 1.0) < 0.001 and abs(scale_y - 1.0) < 0.001:
        return list(slots)

    scaled: list[ParkingSlot] = []
    for slot in slots:
        polygon = Polygon(
            points=[
                Point(x=point.x * scale_x, y=point.y * scale_y)
                for point in slot.polygon.points
            ]
        )
        scaled.append(slot.model_copy(update={"polygon": polygon}))
    return scaled
