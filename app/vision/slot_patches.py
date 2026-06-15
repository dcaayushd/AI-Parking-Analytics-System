"""Perspective correction shared by training and inference on calibrated spaces."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import cv2
import numpy as np

from app.models import ParkingSlot

SIZE = 32
SLOT_MARGIN = 3
WIDE_MARGIN = 6
_FULL = np.array([[0, 0], [31, 0], [31, 31], [0, 31]], dtype=np.float32)
_FOLD = SIZE - 1 - SLOT_MARGIN
_CORNER_Y, _CORNER_X = np.nonzero(np.add.outer(np.arange(SIZE), np.arange(SIZE)) < _FOLD)


def corner_views(patches: np.ndarray) -> np.ndarray:
    """Hide one corner at a time by reflecting pixels from inside the stall.

    The four blocks preserve the original orientation and the center. These
    synthetic views are used only to challenge a tentative occupied decision.
    """
    views = np.broadcast_to(patches, (4, *patches.shape)).copy()
    for k, block in enumerate(views):
        rotated = np.rot90(block, k, axes=(1, 2))
        rotated[:, _CORNER_Y, _CORNER_X] = rotated[:, _FOLD - _CORNER_X, _FOLD - _CORNER_Y]
    return views.reshape(-1, SIZE, SIZE, 3)


@lru_cache(maxsize=4096)
def _transform(
    corners: tuple[tuple[float, float], ...], width: int, height: int, margin: int
) -> np.ndarray | None:
    # Key by coordinates and dimensions, never by a potentially reused slot ID.
    points = np.asarray(corners, dtype=np.float32)
    if (
        not np.isfinite(points).all()
        or points.min() < 0
        or points[:, 0].max() > width
        or points[:, 1].max() > height
    ):
        return None
    np.minimum(points, (width - 1, height - 1), out=points)
    if not cv2.isContourConvex(points) or min(cv2.minAreaRect(points)[1]) < 5:
        return None
    if not margin:
        # The original forest was trained in the layout's vertex order.
        return cv2.getPerspectiveTransform(points, _FULL)

    # Use the same view for any starting corner and either winding. Put the
    # longer pair of opposite edges along the horizontal axis.
    if cv2.contourArea(points, oriented=True) < 0:
        points = points[::-1]
    first = int(np.lexsort((points[:, 0], points[:, 1]))[0])
    points = np.roll(points, -first, axis=0)
    edges = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
    if edges[0] + edges[2] < edges[1] + edges[3]:
        points = np.roll(points, -1, axis=0)
    destination = np.clip(_FULL, margin, SIZE - 1 - margin)
    transform = cv2.getPerspectiveTransform(points, destination)
    # A perspective singularity in the expanded crop makes the surroundings unusable.
    try:
        inverse = np.linalg.inv(transform)
    except np.linalg.LinAlgError:
        return None
    denominators = _FULL @ inverse[2, :2] + inverse[2, 2]
    if not np.isfinite(denominators).all() or denominators.min() <= 0 <= denominators.max():
        return None
    return transform


def slot_patches(
    frame: np.ndarray, slots: Sequence[ParkingSlot], *, margin: int = 0
) -> tuple[list[int], np.ndarray]:
    """Return valid indices and rectified BGR crops. Zero margin preserves the forest layout."""
    if margin not in (0, SLOT_MARGIN, WIDE_MARGIN):
        raise ValueError("Unsupported slot crop margin")
    height, width = frame.shape[:2]
    patches = np.empty((len(slots), SIZE, SIZE, 3), dtype=np.uint8)
    indices: list[int] = []
    for index, slot in enumerate(slots):
        if len(slot.polygon.points) != 4:
            continue
        corners = tuple((p.x, p.y) for p in slot.polygon.points)
        transform = _transform(corners, width, height, margin)
        if transform is not None:
            cv2.warpPerspective(
                frame,
                transform,
                (SIZE, SIZE),
                dst=patches[len(indices)],
                borderMode=cv2.BORDER_REPLICATE if margin else cv2.BORDER_CONSTANT,
            )
            indices.append(index)
    return indices, patches[: len(indices)]
