from __future__ import annotations

from app.models import BoundingBox, ParkingSlot, Point, Polygon


def bbox_center(box: BoundingBox) -> Point:
    return Point(x=(box.x1 + box.x2) / 2, y=(box.y1 + box.y2) / 2)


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
