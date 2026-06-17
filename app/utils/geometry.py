from __future__ import annotations

from math import isfinite

from app.models import BoundingBox, ParkingSlot, Point, Polygon


def bbox_center(box: BoundingBox) -> Point:
    return Point(x=(box.x1 + box.x2) / 2, y=(box.y1 + box.y2) / 2)


def polygon_centroid(polygon: Polygon) -> Point | None:
    """Area-weighted center for either winding order. Skip zero-area polygons."""
    twice_area = x = y = 0.0
    previous = polygon.points[-1]
    for point in polygon.points:
        cross = previous.x * point.y - point.x * previous.y
        twice_area += cross
        x += (previous.x + point.x) * cross
        y += (previous.y + point.y) * cross
        previous = point
    if not twice_area or not all(map(isfinite, (twice_area, x, y))):
        return None
    return Point(x=x / (3 * twice_area), y=y / (3 * twice_area))


def point_in_polygon(point: Point, polygon: Polygon) -> bool:
    inside = False
    points = polygon.points
    count = len(points)
    j = count - 1
    for i in range(count):
        pi = points[i]
        pj = points[j]
        # A straddling edge has nonzero dy. Its sign determines the intersection.
        intersects = ((pi.y > point.y) != (pj.y > point.y)) and (
            point.x < (pj.x - pi.x) * (point.y - pi.y) / (pj.y - pi.y) + pi.x
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def bbox_overlaps_slot(box: BoundingBox, slot: ParkingSlot) -> bool:
    return point_in_polygon(bbox_center(box), slot.polygon)
