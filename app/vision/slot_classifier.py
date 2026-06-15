"""CPU occupancy classifier for calibrated quadrilateral stalls.

Only sampled BGR pixels enter the model. The same feature extractor is used for
training and serving. Neither a file name nor the identity of a stall is a feature.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from app.models import ParkingSlot
from app.vision.slot_patches import SIZE, SLOT_MARGIN, WIDE_MARGIN, corner_views, slot_patches

FEATURE_VERSION = "slot-texture-v1"
FEATURE_COUNT = 48
CNN_VERSION = "slot-cnn-v2"
MULTISCALE_VERSION = "slot-cnn-v3"
ROBUST_VERSION = "slot-cnn-v4"
CNN_SCHEMAS = (CNN_VERSION, MULTISCALE_VERSION, ROBUST_VERSION)
# Validation favored the tighter crop, where the target occupies more pixels.
CONTEXT_WEIGHT = 0.4
REVIEW_RADIUS = 5.0


def slot_features(frame: np.ndarray, slots: Sequence[ParkingSlot]) -> tuple[list[int], np.ndarray]:
    """Return the original indices and features of usable, fully visible stalls."""
    indices, patches = slot_patches(frame, slots)
    if not indices:
        return [], np.empty((0, FEATURE_COUNT), dtype=np.float32)
    return indices, _texture_features(patches)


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
class SlotClassifier(ABC):
    version: str
    training_days: frozenset[str]

    @abstractmethod
    def predict(self, frame: np.ndarray, slots: Sequence[ParkingSlot]) -> list[float | None]:
        """Map each slot to an occupancy score or None if it cannot be scored."""

    @staticmethod
    def load(path: Path) -> SlotClassifier:
        if not path.is_file():
            raise ValueError(f"Slot classifier does not exist: {path}")
        digest = sha256(path.read_bytes()).hexdigest()[:16]
        try:
            storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
            try:
                schema = storage.getNode("features").string()
                if schema != FEATURE_VERSION and schema not in CNN_SCHEMAS:
                    raise ValueError(f"Incompatible slot feature schema in {path}")
                version = f"{schema}:{digest}"
                days = storage.getNode("training_days")
                training_days = frozenset(days.at(i).string() for i in range(days.size()))
                if not training_days or "" in training_days:
                    raise ValueError(f"Missing training days in {path}")
                if schema in CNN_SCHEMAS:
                    return SlotCNN.from_storage(storage, version, training_days, schema)
                forest = cv2.ml.RTrees.create()
                forest.read(storage.getNode("model"))
            finally:
                storage.release()
        except (cv2.error, SystemError) as exc:
            raise ValueError(f"Could not read slot classifier: {path}") from exc
        if (
            not forest.isTrained()
            or not forest.isClassifier()
            or forest.getVarCount() != FEATURE_COUNT
        ):
            raise ValueError(f"Invalid slot classifier: {path}")
        return _SlotForest(version, training_days, forest)


@dataclass(frozen=True)
class _SlotForest(SlotClassifier):
    forest: cv2.ml.RTrees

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


@dataclass(frozen=True)
class SlotNetwork:
    """One independent OpenCV DNN and its mutable inference buffers."""

    net: cv2.dnn.Net
    _lock: Lock = field(default_factory=Lock, init=False, repr=False, compare=False)

    @classmethod
    def read(cls, storage: cv2.FileStorage, key: str) -> SlotNetwork:
        buf = storage.getNode(key).mat()
        if buf is None or buf.dtype != np.uint8 or buf.size == 0:
            raise ValueError(f"Missing ONNX network: {key}")
        network = cls(cv2.dnn.readNetFromONNX(np.asarray(buf, dtype=np.uint8).ravel()))
        # Check input, output and dynamic batch before serving frames.
        probe = network.logits(np.zeros((2, SIZE, SIZE, 3), dtype=np.uint8))
        if not np.isfinite(probe).all():
            raise ValueError("Invalid network output")
        return network

    def logits(self, patches: np.ndarray) -> np.ndarray:
        blob = np.ascontiguousarray(patches.transpose(0, 3, 1, 2), dtype=np.float32)
        blob /= 127.5
        blob -= 1
        # A Net has mutable input/output buffers, even across different requests.
        with self._lock:
            self.net.setInput(blob)
            output = self.net.forward().copy()
        if output.shape != (len(patches), 1):
            raise ValueError("Expected a single occupancy logit per slot")
        return output[:, 0]

    def review(self, patches: np.ndarray, center: float) -> tuple[np.ndarray, np.ndarray]:
        """Average mirrored views near the decision boundary, skipping easy cases."""
        logits = self.logits(patches)
        review = np.abs(logits - center) < REVIEW_RADIUS
        if review.any():
            crops = patches[review]
            views = np.concatenate((crops[:, ::-1], crops[:, :, ::-1], crops[:, ::-1, ::-1]))
            extra = self.logits(views).reshape(3, -1)
            logits[review] = (logits[review] + extra.sum(axis=0)) * 0.25
        return logits, np.flatnonzero(review)


@dataclass(frozen=True)
class SlotCNN(SlotClassifier):
    """Score calibrated stalls without importing PyTorch in the service."""

    close: SlotNetwork
    logit_center: float
    logit_scale: float
    wide: SlotNetwork | None = None
    occlusion: SlotNetwork | None = None

    @classmethod
    def from_storage(
        cls, storage: cv2.FileStorage, version: str, days: frozenset[str], schema: str
    ) -> SlotCNN:
        center = storage.getNode("logit_center")
        scale = storage.getNode("logit_scale")
        if (
            not center.isReal()
            or not scale.isReal()
            or not np.isfinite([center.real(), scale.real()]).all()
            or scale.real() <= 0
        ):
            raise ValueError("Invalid slot decision parameters")
        if (
            schema == ROBUST_VERSION
            and storage.getNode("occlusion_check").string() != "reflect-corners"
        ):
            raise ValueError("Invalid occlusion check")
        wide = SlotNetwork.read(storage, "context_onnx") if schema != CNN_VERSION else None
        occlusion = (
            SlotNetwork.read(storage, "occlusion_onnx") if schema == ROBUST_VERSION else None
        )
        return cls(
            version,
            days,
            SlotNetwork.read(storage, "onnx"),
            center.real(),
            scale.real(),
            wide,
            occlusion,
        )

    def _score_batch(
        self, frame: np.ndarray, slots: Sequence[ParkingSlot], patches: np.ndarray
    ) -> np.ndarray:
        logits, review = self.close.review(patches, self.logit_center)
        if self.wide is None or not len(review):
            return logits

        uncertain = [slots[i] for i in review]
        valid, wider = slot_patches(frame, uncertain, margin=WIDE_MARGIN)
        # A singularity in the expanded crop invalidates only its own decision.
        selected = review[valid]
        first = logits[selected]
        logits[review] = np.nan
        if valid:
            wide, _ = self.wide.review(wider, self.logit_center)
            agree = (first - self.logit_center) * (wide - self.logit_center) >= 0
            fused = (1.0 - CONTEXT_WEIGHT) * first + CONTEXT_WEIGHT * wide
            logits[selected] = np.where(agree, fused, np.nan)
        if self.occlusion is not None:
            # A neighboring vehicle can dominate one corner of an empty stall.
            # Synthetic views may veto a positive, never create a new decision.
            positive = selected[logits[selected] > self.logit_center]
            if len(positive):
                views = corner_views(patches[positive])
                checks = self.occlusion.logits(views).reshape(4, -1)
                unstable = ~np.isfinite(checks) | (checks < self.logit_center - REVIEW_RADIUS)
                logits[positive[unstable.any(axis=0)]] = np.nan
        return logits

    def predict(self, frame: np.ndarray, slots: Sequence[ParkingSlot]) -> list[float | None]:
        indices, patches = slot_patches(frame, slots, margin=SLOT_MARGIN)
        scores: list[float | None] = [None] * len(slots)
        if not indices:
            return scores
        # A blank or clipped stall can be surrounded by a sharp, well-lit scene.
        # Test only the stall interior so nearby paint or vehicles cannot mask it.
        gray = cv2.cvtColor(patches.reshape(-1, SIZE, 3), cv2.COLOR_BGR2GRAY)
        core = slice(SLOT_MARGIN, -SLOT_MARGIN)
        visible = np.ptp(gray.reshape(-1, SIZE, SIZE)[:, core, core], axis=(1, 2)) >= 5
        rows = np.flatnonzero(visible)
        # Bound activation memory, including up to four corner views per crop.
        for start in range(0, len(rows), 64):
            batch = rows[start : start + 64]
            batch_slots = [slots[indices[row]] for row in batch]
            logits = self._score_batch(frame, batch_slots, patches[batch])
            adjusted = (logits - self.logit_center) / self.logit_scale
            values = 1.0 / (1.0 + np.exp(-np.clip(adjusted, -40, 40)))
            for i, row in enumerate(batch):
                if np.isfinite(logits[i]):
                    scores[indices[row]] = float(values[i])
        return scores
