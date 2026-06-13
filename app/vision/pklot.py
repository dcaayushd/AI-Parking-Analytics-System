from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians, sin
from pathlib import Path
import re
from statistics import median
from typing import Any
import xml.etree.ElementTree as ET

import cv2

from app.models import Camera, OccupancyState, ParkingSlot, Point, Polygon, SlotObservationInput


PKLOT_KNOWN_LOTS = {"PUCPR", "UFPR04", "UFPR05"}


@dataclass(frozen=True)
class PKLotSpace:
    id: str
    occupied: bool | None
    polygon: Polygon


@dataclass(frozen=True)
class PKLotAnnotation:
    xml_path: Path
    image_path: Path | None
    lot_id: str
    weather: str | None
    capture_date: str | None
    spaces: list[PKLotSpace]

    @property
    def occupied_count(self) -> int:
        return sum(1 for space in self.spaces if space.occupied is True)

    @property
    def free_count(self) -> int:
        return sum(1 for space in self.spaces if space.occupied is False)

    @property
    def unknown_count(self) -> int:
        return sum(1 for space in self.spaces if space.occupied is None)


def parse_pklot_xml(xml_path: Path, image_path: Path | None = None) -> PKLotAnnotation:
    """Parse one PKLot XML annotation into calibrated parking-space polygons."""
    xml_path = xml_path.expanduser().resolve()
    if image_path is None:
        candidate = xml_path.with_suffix(".jpg")
        image_path = candidate if candidate.exists() else None

    tree = ET.parse(xml_path)
    root = tree.getroot()
    spaces: list[PKLotSpace] = []
    for index, element in enumerate(_iter_space_elements(root), start=1):
        polygon = _polygon_from_contour(element) or _polygon_from_rotated_rect(element)
        if polygon is None:
            continue
        raw_id = element.attrib.get("id") or element.attrib.get("name") or str(index)
        spaces.append(
            PKLotSpace(
                id=_safe_id(raw_id),
                occupied=_parse_occupied(element.attrib.get("occupied")),
                polygon=polygon,
            )
        )

    lot_id, weather, capture_date = _metadata_from_path(xml_path)
    return PKLotAnnotation(
        xml_path=xml_path,
        image_path=image_path.expanduser().resolve() if image_path is not None else None,
        lot_id=lot_id,
        weather=weather,
        capture_date=capture_date,
        spaces=spaces,
    )


def slots_from_pklot_annotation(
    annotation: PKLotAnnotation,
    site_id: str | None = None,
    zone_id: str | None = None,
    layout_version: str | None = None,
) -> list[ParkingSlot]:
    site = site_id or f"pklot-{annotation.lot_id.lower()}"
    zone = zone_id or "-".join(
        part for part in [annotation.lot_id.lower(), (annotation.weather or "").lower()] if part
    )
    layout = layout_version or f"pklot-{annotation.lot_id.lower()}-layout-v1"
    return [
        ParkingSlot(
            id=f"{annotation.lot_id}-{space.id}",
            site_id=site,
            zone_id=zone,
            polygon=space.polygon,
            slot_type="standard",
            layout_version=layout,
            active=True,
        )
        for space in annotation.spaces
    ]


def observations_from_pklot_annotation(
    annotation: PKLotAnnotation,
    *,
    occupied_score: float = 0.95,
    free_score: float = 0.05,
    quality_score: float = 1.0,
) -> list[SlotObservationInput]:
    observations: list[SlotObservationInput] = []
    for space in annotation.spaces:
        if space.occupied is None:
            continue
        observations.append(
            SlotObservationInput(
                slot_id=f"{annotation.lot_id}-{space.id}",
                occupancy_score=occupied_score if space.occupied else free_score,
                quality_score=quality_score,
                fusion_source="edge_only",
            )
        )
    return observations


def camera_from_pklot_annotation(
    annotation: PKLotAnnotation,
    *,
    camera_id: str | None = None,
    site_id: str | None = None,
    calibration_version: str | None = None,
) -> Camera:
    width, height = _image_dimensions(annotation.image_path)
    site = site_id or f"pklot-{annotation.lot_id.lower()}"
    reference_image_uri = _public_data_uri(annotation.image_path)
    stream_uri = reference_image_uri
    if reference_image_uri and reference_image_uri.startswith("/data/"):
        stream_uri = f"file://{reference_image_uri.lstrip('/')}"
    return Camera(
        id=camera_id or f"pklot-{annotation.lot_id.lower()}-camera",
        name=f"PKLot {annotation.lot_id} Camera",
        site_id=site,
        stream_uri=stream_uri,
        calibration_version=calibration_version or f"pklot-{annotation.lot_id.lower()}-v1",
        frame_width=width,
        frame_height=height,
        reference_image_uri=reference_image_uri,
        enabled=True,
    )


def layout_from_pklot_xml(
    xml_path: Path,
    *,
    camera_id: str | None = None,
    site_id: str | None = None,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    annotation = parse_pklot_xml(xml_path)
    camera = camera_from_pklot_annotation(annotation, camera_id=camera_id, site_id=site_id)
    slots = slots_from_pklot_annotation(annotation, site_id=camera.site_id)
    return {
        "schema_version": "1.0",
        "source": source or {},
        "camera": camera.model_dump(),
        "slots": [slot.model_dump(mode="json") for slot in slots],
        "labels": {
            f"{annotation.lot_id}-{space.id}": (
                OccupancyState.occupied.value
                if space.occupied
                else OccupancyState.free.value
                if space.occupied is False
                else OccupancyState.unknown.value
            )
            for space in annotation.spaces
        },
    }


def augment_visible_pklot_slots(camera: Camera, slots: list[ParkingSlot]) -> list[ParkingSlot]:
    """Add visible PUCPR spaces that are not included in the PKLot XML subset.

    The public PKLot PUCPR XML labels only annotate a 100-space evaluation subset.
    The reference image visibly contains additional rows, curb-side stalls, and
    left/right row extensions. This deterministic augmentation keeps the trusted
    XML polygons and infers supplemental polygons by extending the calibrated
    stall lattice for this camera.
    """
    if not _should_augment_pucpr_layout(camera, slots):
        return slots

    generated = _pucpr_visible_supplemental_slots(camera, slots)
    existing_ids = {slot.id for slot in slots}
    supplemental = [
        slot
        for slot in generated
        if slot.id not in existing_ids and _polygon_area(slot.polygon) >= 80.0
    ]
    return [*slots, *supplemental]


def _should_augment_pucpr_layout(camera: Camera, slots: list[ParkingSlot]) -> bool:
    if camera.id != "pklot-pucpr-camera" and camera.site_id != "pklot-pucpr":
        return False
    if any(slot.id.startswith("PUCPR-AUG-") for slot in slots):
        return False
    slot_ids = {slot.id for slot in slots}
    if "PUCPR-1" not in slot_ids or "PUCPR-100" not in slot_ids:
        return False
    width = camera.frame_width or 0
    height = camera.frame_height or 0
    return abs(width - 1280) <= 8 and abs(height - 720) <= 8


def _pucpr_visible_supplemental_slots(
    camera: Camera,
    slots: list[ParkingSlot],
) -> list[ParkingSlot]:
    by_number = {
        int(slot.id.rsplit("-", 1)[1]): slot
        for slot in slots
        if slot.id.startswith("PUCPR-") and slot.id.rsplit("-", 1)[1].isdigit()
    }
    rows = [
        _numbered_row(by_number, 1, 22),
        _numbered_row(by_number, 23, 44),
        _numbered_row(by_number, 45, 66),
        _numbered_row(by_number, 67, 88),
        _numbered_row(by_number, 89, 100),
    ]
    if any(not row for row in rows):
        return []

    candidates: list[ParkingSlot] = []

    def add_candidates(candidate_slots: list[ParkingSlot]) -> None:
        candidates.extend(candidate_slots)

    # Rows above the XML subset. These are visible in the camera image but absent
    # from the PKLot annotation, so they are analyzed using vision evidence.
    add_candidates(_shifted_full_row(rows[0], camera, left_count=7, right_count=4, y_offset=-176))
    add_candidates(_shifted_full_row(rows[0], camera, left_count=7, right_count=4, y_offset=-92))

    # Lateral row extensions for the annotated rows.
    add_candidates(_row_extensions(rows[0], camera, left_count=7, right_count=4))
    add_candidates(_row_extensions(rows[1], camera, left_count=5, right_count=3))
    add_candidates(_row_extensions(rows[2], camera, left_count=5, right_count=3))
    add_candidates(_row_extensions(rows[3], camera, left_count=3, right_count=2))
    add_candidates(_row_extensions(rows[4], camera, left_count=1, right_count=9))

    # Visitor spaces along the bottom edge are visible in the camera image but
    # outside the original 100-space XML subset.
    add_candidates(_shifted_full_row(rows[4], camera, left_count=0, right_count=6, y_offset=138))

    visible_candidates = [
        slot
        for slot in candidates
        if _polygon_area(slot.polygon) >= 80.0 and not _is_pucpr_drive_aisle_slot(slot)
    ]
    visible_candidates.extend(_pucpr_yellow_review_slots(camera, rows[4][0]))
    visible_candidates.extend(_pucpr_lower_right_curb_slots(camera, rows[4][0]))
    return [
        slot.model_copy(update={"id": f"PUCPR-AUG-{index:03d}"})
        for index, slot in enumerate(visible_candidates, start=1)
    ]


def _is_pucpr_drive_aisle_slot(slot: ParkingSlot) -> bool:
    """Reject supplemental candidates that land in visible drive aisles.

    The trusted PKLot XML polygons remain untouched. This guard only applies to
    inferred PUCPR supplemental spaces where the extrapolated row lattice can
    otherwise run into the right-side access road or the bottom circulation lane.
    """
    center_x, center_y = _slot_center(slot)
    return (
        (center_y < 70.0 and center_x >= 990.0)
        or (80.0 <= center_y <= 145.0 and center_x >= 1000.0)
        or (160.0 <= center_y <= 230.0 and center_x >= 1060.0)
        or (240.0 <= center_y <= 390.0 and center_x >= 1080.0)
        or (390.0 < center_y <= 590.0 and center_x >= 1120.0)
        or (center_y >= 620.0 and center_x >= 1010.0)
    )


def _pucpr_yellow_review_slots(
    camera: Camera,
    template_slot: ParkingSlot,
) -> list[ParkingSlot]:
    """Explicit PUCPR spaces called out during overlay visual review."""
    polygons = [
        # Top-right marked stalls that remain visible before the tree canopy.
        [(984.0, 0.0), (1019.0, 0.0), (1025.0, 47.0), (989.0, 48.0)],
        [(1020.0, 0.0), (1054.0, 0.0), (1060.0, 47.0), (1025.0, 48.0)],
        [(1055.0, 0.0), (1091.0, 0.0), (1097.0, 45.0), (1061.0, 47.0)],
        # Curb-side vertical bay at the top-right island.
        [(982.0, 48.0), (1018.0, 50.0), (1027.0, 129.0), (990.0, 134.0)],
        # Right-side curb bays visible beside the sign/tree line.
        [(1162.0, 205.0), (1217.0, 225.0), (1210.0, 286.0), (1152.0, 270.0)],
        [(1164.0, 260.0), (1225.0, 278.0), (1216.0, 339.0), (1152.0, 323.0)],
    ]
    return _pucpr_manual_slots(camera, template_slot, polygons)


def _pucpr_lower_right_curb_slots(
    camera: Camera,
    template_slot: ParkingSlot,
) -> list[ParkingSlot]:
    """Hand-calibrated PUCPR curb spaces visible outside the XML subset."""
    polygons = [
        [(1120.0, 482.0), (1200.0, 458.0), (1228.0, 522.0), (1150.0, 548.0)],
        [(1134.0, 535.0), (1216.0, 514.0), (1244.0, 576.0), (1160.0, 604.0)],
        [(1148.0, 590.0), (1236.0, 572.0), (1262.0, 636.0), (1176.0, 664.0)],
        [(1168.0, 648.0), (1264.0, 632.0), (1280.0, 700.0), (1190.0, 720.0)],
    ]
    return _pucpr_manual_slots(camera, template_slot, polygons)


def _pucpr_manual_slots(
    camera: Camera,
    template_slot: ParkingSlot,
    polygons: list[list[tuple[float, float]]],
) -> list[ParkingSlot]:
    """Create hand-reviewed supplemental PUCPR polygons."""
    width = float(camera.frame_width or 1280)
    height = float(camera.frame_height or 720)
    slots: list[ParkingSlot] = []
    for polygon_points in polygons:
        polygon = Polygon(
            points=[
                Point(
                    x=min(max(x, 0.0), width),
                    y=min(max(y, 0.0), height),
                )
                for x, y in polygon_points
            ]
        )
        slots.append(
            ParkingSlot(
                id=template_slot.id,
                site_id=template_slot.site_id,
                zone_id="pucpr-visible-augmented",
                polygon=polygon,
                slot_type=template_slot.slot_type,
                layout_version=f"{template_slot.layout_version}+visible-v5",
                active=template_slot.active,
            )
        )
    return slots


def _numbered_row(
    by_number: dict[int, ParkingSlot],
    start: int,
    end: int,
) -> list[ParkingSlot]:
    return sorted(
        [by_number[number] for number in range(start, end + 1) if number in by_number],
        key=lambda slot: _slot_center(slot)[0],
    )


def _shifted_full_row(
    source_row: list[ParkingSlot],
    camera: Camera,
    *,
    left_count: int,
    right_count: int,
    y_offset: float,
) -> list[ParkingSlot]:
    spacing = _median_slot_spacing(source_row)
    first = source_row[0]
    last = source_row[-1]
    virtual_slots: list[tuple[ParkingSlot, float]] = []
    virtual_slots.extend((first, -spacing * index) for index in range(left_count, 0, -1))
    virtual_slots.extend((slot, 0.0) for slot in source_row)
    virtual_slots.extend((last, spacing * index) for index in range(1, right_count + 1))
    return [
        _translated_slot(slot, camera, dx=x_offset, dy=y_offset) for slot, x_offset in virtual_slots
    ]


def _row_extensions(
    source_row: list[ParkingSlot],
    camera: Camera,
    *,
    left_count: int,
    right_count: int,
) -> list[ParkingSlot]:
    spacing = _median_slot_spacing(source_row)
    first = source_row[0]
    last = source_row[-1]
    extended = [
        _translated_slot(first, camera, dx=-spacing * index, dy=0.0)
        for index in range(left_count, 0, -1)
    ]
    extended.extend(
        _translated_slot(last, camera, dx=spacing * index, dy=0.0)
        for index in range(1, right_count + 1)
    )
    return extended


def _translated_slot(
    slot: ParkingSlot,
    camera: Camera,
    *,
    dx: float,
    dy: float,
) -> ParkingSlot:
    width = float(camera.frame_width or 1280)
    height = float(camera.frame_height or 720)
    polygon = Polygon(
        points=[
            Point(
                x=min(max(point.x + dx, 0.0), width),
                y=min(max(point.y + dy, 0.0), height),
            )
            for point in slot.polygon.points
        ]
    )
    return ParkingSlot(
        id=slot.id,
        site_id=slot.site_id,
        zone_id="pucpr-visible-augmented",
        polygon=polygon,
        slot_type=slot.slot_type,
        layout_version=f"{slot.layout_version}+visible-v5",
        active=slot.active,
    )


def _median_slot_spacing(row: list[ParkingSlot]) -> float:
    centers = [_slot_center(slot)[0] for slot in row]
    gaps = [right - left for left, right in zip(centers, centers[1:]) if right > left]
    if not gaps:
        return 40.0
    return float(median(gaps))


def _slot_center(slot: ParkingSlot) -> tuple[float, float]:
    points = slot.polygon.points
    return (
        sum(point.x for point in points) / len(points),
        sum(point.y for point in points) / len(points),
    )


def _polygon_area(polygon: Polygon) -> float:
    points = polygon.points
    area = 0.0
    for current, following in zip(points, [*points[1:], points[0]]):
        area += current.x * following.y - following.x * current.y
    return abs(area) / 2.0


def _iter_space_elements(root: ET.Element) -> list[ET.Element]:
    spaces: list[ET.Element] = []
    for element in root.iter():
        tag = _local_name(element.tag)
        if tag not in {"space", "parking"}:
            continue
        if "occupied" not in element.attrib and _polygon_from_contour(element) is None:
            continue
        spaces.append(element)
    return spaces


def _polygon_from_contour(element: ET.Element) -> Polygon | None:
    contour = _first_child(element, "contour")
    if contour is None:
        return None
    points = []
    for point in contour.iter():
        if _local_name(point.tag) != "point":
            continue
        parsed = _point_from_attrs(point.attrib)
        if parsed is not None:
            points.append(parsed)
    if len(points) < 3:
        return None
    return Polygon(points=points)


def _polygon_from_rotated_rect(element: ET.Element) -> Polygon | None:
    rotated = _first_child(element, "rotatedRect")
    if rotated is None:
        return None
    center_element = _first_child(rotated, "center")
    size_element = _first_child(rotated, "size")
    angle_element = _first_child(rotated, "angle")
    if center_element is None or size_element is None:
        return None

    center = _point_from_attrs(center_element.attrib)
    width = _float_attr(size_element.attrib, "w", "width")
    height = _float_attr(size_element.attrib, "h", "height")
    angle = _float_attr(angle_element.attrib if angle_element is not None else {}, "d", "angle")
    if center is None or width is None or height is None:
        return None
    angle = angle or 0.0

    half_width = width / 2.0
    half_height = height / 2.0
    theta = radians(angle)
    corners = [
        (-half_width, -half_height),
        (half_width, -half_height),
        (half_width, half_height),
        (-half_width, half_height),
    ]
    points = [
        Point(
            x=center.x + dx * cos(theta) - dy * sin(theta),
            y=center.y + dx * sin(theta) + dy * cos(theta),
        )
        for dx, dy in corners
    ]
    return Polygon(points=points)


def _first_child(element: ET.Element, name: str) -> ET.Element | None:
    for child in element:
        if _local_name(child.tag) == name:
            return child
    return None


def _point_from_attrs(attrs: dict[str, str]) -> Point | None:
    x = _float_attr(attrs, "x")
    y = _float_attr(attrs, "y")
    if x is None or y is None:
        return None
    return Point(x=x, y=y)


def _float_attr(attrs: dict[str, str], *names: str) -> float | None:
    for name in names:
        raw = attrs.get(name)
        if raw is None:
            continue
        try:
            return float(raw)
        except ValueError:
            return None
    return None


def _parse_occupied(raw: str | None) -> bool | None:
    if raw is None:
        return None
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "occupied"}:
        return True
    if normalized in {"0", "false", "no", "empty", "free"}:
        return False
    return None


def _metadata_from_path(xml_path: Path) -> tuple[str, str | None, str | None]:
    parts = list(xml_path.parts)
    for index, part in enumerate(parts):
        if part in PKLOT_KNOWN_LOTS:
            weather = parts[index + 1] if len(parts) > index + 1 else None
            capture_date = parts[index + 2] if len(parts) > index + 2 else None
            return part, weather, capture_date
    return _safe_id(xml_path.parent.parent.name or "pklot"), xml_path.parent.name, None


def _image_dimensions(path: Path | None) -> tuple[int | None, int | None]:
    if path is None or not path.exists():
        return None, None
    image = cv2.imread(str(path))
    if image is None:
        return None, None
    height, width = image.shape[:2]
    return width, height


def _public_data_uri(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        relative = path.resolve().relative_to(Path.cwd().resolve())
    except ValueError:
        return f"file://{path}"
    if relative.parts and relative.parts[0] == "data":
        return f"/{relative.as_posix()}"
    return f"file://{path}"


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _safe_id(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", raw).strip("-") or "unknown"
