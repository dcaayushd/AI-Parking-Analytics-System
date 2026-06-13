"""CPU occupancy classifier for calibrated quadrilateral stalls.

Only sampled BGR pixels enter the model. The same feature extractor is used for
training and serving. Neither a file name nor the identity of a stall is a feature.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from app.models import ParkingSlot

FEATURE_VERSION = "slot-texture-v1"
FEATURE_COUNT = 48
_DESTINATION = np.array([[0, 0], [31, 0], [31, 31], [0, 31]], dtype=np.float32)


def slot_features(frame: np.ndarray, slots: Sequence[ParkingSlot]) -> tuple[list[int], np.ndarray]:
    """Return the original indices and features of usable, fully visible stalls."""
    height, width = frame.shape[:2]
    patches = np.empty((len(slots), 32, 32, 3), dtype=np.uint8)
    indices: list[int] = []
    for index, slot in enumerate(slots):
        if len(slot.polygon.points) != 4:
            continue
        points = np.array([(p.x, p.y) for p in slot.polygon.points], dtype=np.float32)
        if (
            not np.isfinite(points).all()
            or points.min() < 0
            or points[:, 0].max() > width
            or points[:, 1].max() > height
        ):
            continue
        # Layouts can use width and height as the outer image boundaries.
        np.minimum(points, (width - 1, height - 1), out=points)
        if not cv2.isContourConvex(points) or min(cv2.minAreaRect(points)[1]) < 5:
            continue
        transform = cv2.getPerspectiveTransform(points, _DESTINATION)
        cv2.warpPerspective(frame, transform, (32, 32), dst=patches[len(indices)])
        indices.append(index)
    if not indices:
        return [], np.empty((0, FEATURE_COUNT), dtype=np.float32)
    return indices, _texture_features(patches[: len(indices)])


def _texture_features(patches: np.ndarray) -> np.ndarray:
    # Batch color conversion. Gradients stay inside their respective patches.
    pixels = patches.reshape(-1, 32, 3)
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY).reshape(-1, 32, 32).astype(np.float32)
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV).reshape(-1, 32, 32, 3)
    saturation = hsv[:, :, :, 1].astype(np.float32)
    columns: list[np.ndarray] = []
    axes = (1, 2)

    # Contrast in the core helps distinguish a parked vehicle from boundary markings.
    for crop in (slice(None), slice(8, 24)):
        g = gray[:, crop, crop]
        s = saturation[:, crop, crop]
        dx = np.abs(np.diff(g, axis=2))
        dy = np.abs(np.diff(g, axis=1))
        gradient = dx[:, :-1, :] + dy[:, :, :-1]
        for channel in (g, s, dx, dy, gradient):
            columns.extend((channel.mean(axes), channel.std(axes), channel.max(axes)))
        columns.extend(
            (
                g.min(axes),
                (gradient > 20).mean(axes),
                (gradient > 60).mean(axes),
                (g < 50).mean(axes),
                (g > 205).mean(axes),
            )
        )

    # Pool over a 4x4 grid without tying features to a specific orientation.
    grid = gray.reshape(-1, 4, 8, 4, 8)
    for pooled in (grid.mean((2, 4)), grid.std((2, 4))):
        columns.extend((pooled.max(axes), pooled.min(axes), pooled.mean(axes), pooled.std(axes)))
    return np.column_stack(columns).astype(np.float32)


@dataclass(frozen=True)
class SlotClassifier:
    forest: cv2.ml.RTrees
    version: str
    training_days: frozenset[str]

    @classmethod
    def load(cls, path: Path) -> SlotClassifier:
        if not path.is_file():
            raise ValueError(f"Slot classifier does not exist: {path}")
        try:
            storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
            try:
                if storage.getNode("features").string() != FEATURE_VERSION:
                    raise ValueError(f"Incompatible slot feature schema in {path}")
                days = storage.getNode("training_days")
                training_days = frozenset(days.at(i).string() for i in range(days.size()))
                forest = cv2.ml.RTrees.create()
                forest.read(storage.getNode("model"))
            finally:
                storage.release()
        except (cv2.error, SystemError) as exc:
            raise ValueError(f"Could not read slot classifier: {path}") from exc
        if (
            not training_days
            or not forest.isTrained()
            or not forest.isClassifier()
            or forest.getVarCount() != FEATURE_COUNT
        ):
            raise ValueError(f"Invalid slot classifier: {path}")
        digest = sha256(path.read_bytes()).hexdigest()[:16]
        return cls(forest, f"{FEATURE_VERSION}:{digest}", training_days)

    def predict(self, frame: np.ndarray, slots: Sequence[ParkingSlot]) -> list[float | None]:
        """Return the fraction of trees voting occupied, or None for invalid geometry."""
        indices, features = slot_features(frame, slots)
        scores: list[float | None] = [None] * len(slots)
        if indices:
            votes = self.forest.getVotes(features, 0)
            # OpenCV places class labels in the first row.
            if not np.array_equal(votes[0], [0, 1]):
                raise ValueError("Expected slot classifier labels 0 (free) and 1 (occupied)")
            for index, (free, occupied) in zip(indices, votes[1:], strict=True):
                scores[index] = float(occupied / (occupied + free))
        return scores
