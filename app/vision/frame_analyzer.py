from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from app.config import settings
from app.models import (
    FusionSource,
    ParkingSlot,
    Point,
    SlotObservationInput,
    SlotTexture,
    VehicleDetection,
)
from app.utils.geometry import point_in_polygon
from app.vision.occupancy import MIN_OBSERVATION_QUALITY
from app.vision.slot_classifier import SlotClassifier
from app.vision.slot_patches import SIZE, SLOT_MARGIN, slot_patches


VEHICLE_CLASS_NAMES = {
    "car",
    "vehicle",
    "motorcycle",
    "bus",
    "truck",
    "van",
    "bicycle",
}


@dataclass(frozen=True)
class FrameQuality:
    blur_score: float
    brightness_score: float

    @property
    def quality_score(self) -> float:
        return round(min(self.blur_score, self.brightness_score), 4)


@dataclass(frozen=True)
class SlotScore:
    slot_id: str
    occupancy_score: float
    quality_score: float
    edge_score: float = 0.0
    detection_overlap: float = 0.0
    detection_confidence: float = 0.0
    fusion_source: FusionSource = "edge_only"
    texture: SlotTexture | None = None

    def observation(self, *, stream_id: str | None = None) -> SlotObservationInput:
        return SlotObservationInput(
            slot_id=self.slot_id,
            occupancy_score=self.occupancy_score,
            quality_score=self.quality_score,
            edge_score=self.edge_score,
            detection_overlap=self.detection_overlap,
            detection_confidence=self.detection_confidence,
            fusion_source=self.fusion_source,
            texture=self.texture,
            confirmation_stream_id=stream_id if self.fusion_source == "slot_classifier" else None,
        )


@dataclass(frozen=True)
class FrameAnalysis:
    scores: list[SlotScore]
    quality: FrameQuality
    model_version: str


@dataclass(frozen=True)
class OccupancyFusionConfig:
    occupied_overlap_threshold: float = settings.ai_occupied_overlap_threshold
    free_overlap_threshold: float = settings.ai_free_overlap_threshold
    no_detection_score_cap: float = settings.ai_no_detection_score_cap
    occupied_score_floor: float = settings.ai_occupied_score_floor
    marginal_occupied_score_floor: float = settings.ai_marginal_occupied_score_floor
    detection_min_confidence: float = settings.ai_detection_min_confidence
    spillover_bbox_share_threshold: float = settings.ai_spillover_bbox_share_threshold
    spillover_score_cap: float = settings.ai_spillover_score_cap
    assignment_margin: float = 0.05


@dataclass(frozen=True)
class DetectionRegion:
    left: int
    top: int
    right: int
    bottom: int
    pixels: int
    confidence: float
    anchor_points: tuple[Point, ...]


@dataclass(frozen=True)
class SlotDetectionMatch:
    slot_coverage: float
    bbox_coverage: float
    confidence: float
    center_inside_slot: bool


@dataclass(frozen=True)
class SlotMaskRegion:
    x: int
    y: int
    width: int
    height: int
    mask: np.ndarray
    pixels: int


@dataclass(frozen=True)
class VehicleBodyEvidence:
    total_area: int
    largest_area: int
    shape_score: float
    roof_score: float = 0.0


class FrameAnalyzer:
    def __init__(
        self,
        fusion_config: OccupancyFusionConfig | None = None,
        *,
        classifier: SlotClassifier | None = None,
    ) -> None:
        self.fusion_config = fusion_config or OccupancyFusionConfig()
        self.classifier = classifier

    @classmethod
    def from_settings(cls) -> FrameAnalyzer:
        path = settings.slot_classifier_path
        return cls(classifier=SlotClassifier.load(Path(path)) if path else None)

    def analyze(
        self,
        frame: np.ndarray,
        slots: list[ParkingSlot],
        detections: list[VehicleDetection] | None = None,
        detector_version: str = "opencv",
    ) -> FrameAnalysis:
        """Score a single frame. None means detector unavailable, [] means no hits."""
        quality = self.quality(frame)
        if self.classifier is not None:
            predictions = self.classifier.predict(frame, slots)
            scores = []
            for slot, score in zip(slots, predictions, strict=True):
                if score is None or not 0.0 <= score <= 1.0:
                    scores.append(SlotScore(slot.id, 0.5, 0.0, fusion_source="slot_classifier"))
                    continue
                scores.append(
                    SlotScore(
                        slot.id,
                        round(score, 4),
                        quality.quality_score,
                        fusion_source="slot_classifier",
                    )
                )
            return FrameAnalysis(scores, quality, self.classifier.version)

        scores, under_covered = self._score_slots(
            frame, self.parking_occupancy_mask(frame), slots, True, detections, quality
        )
        if under_covered:
            scores = [
                score
                if score.fusion_source in {"ai_ambiguous", "ai_occupied"}
                else SlotScore(
                    score.slot_id, score.edge_score, score.quality_score, score.edge_score
                )
                for score in scores
            ]
        if detections is None or under_covered:
            detector_version = f"{detector_version}+calibrated-edge-fallback-v2"
        if self._review_texture(frame, slots, scores):
            detector_version += "+texture-review-v1"
        return FrameAnalysis(scores, quality, detector_version)

    def _review_texture(
        self, frame: np.ndarray, slots: list[ParkingSlot], scores: list[SlotScore]
    ) -> bool:
        """Check the stall interior when the detector offers no decisive support.

        A paint stripe or a cast shadow can have high overall contrast while most
        of the pavement remains uniform. Compare the whole core with the median
        contrast of its 16 tiles. Only fully visible, rectifiable bays qualify.
        """
        review = [
            i
            for i, score in enumerate(scores)
            if score.quality_score >= MIN_OBSERVATION_QUALITY
            and score.fusion_source in {"edge_only", "ai_suppressed", "ai_marginal"}
        ]
        if not review:
            return False
        valid, patches = slot_patches(frame, [slots[i] for i in review], margin=SLOT_MARGIN)
        if not valid:
            return False
        gray = cv2.cvtColor(patches.reshape(-1, SIZE, 3), cv2.COLOR_BGR2GRAY)
        core = gray.reshape(-1, SIZE, SIZE)[:, 6:-6, 6:-6].astype(np.float32)
        means = core.mean(axis=(1, 2))
        contrasts = core.std(axis=(1, 2))
        tiles = core.reshape(-1, 4, 5, 4, 5).std(axis=(2, 4))
        local = np.median(tiles, axis=(1, 2))
        for row, index in enumerate(valid):
            slot_index = review[index]
            score = scores[slot_index]
            mean, contrast, detail = float(means[row]), float(contrasts[row]), float(local[row])
            # Normalize contrast to mid-gray. Bound the gain so sensor noise in
            # deep shadows and highlights on white vehicles cannot dominate.
            gain = min(2.4, max(0.8, 128.0 / max(mean, 1.0)))
            spread, texture = contrast * gain, detail * gain
            clipped = (mean < 5 or mean > 250) and contrast < 3
            if clipped:
                revised = 0.5
            elif spread >= 38 and texture >= 16:
                # A working detector and the shape model can both indicate an
                # empty bay. Borderline texture alone cannot overturn both.
                conflict = (
                    score.fusion_source in {"ai_marginal", "ai_suppressed"}
                    and score.edge_score <= settings.occupancy_exit_threshold
                    and spread + texture < 75
                )
                revised = 0.5 if conflict else max(0.72, score.occupancy_score)
            elif mean >= 65 and spread + texture <= 45:
                revised = min(0.25, score.occupancy_score)
            elif (
                mean >= 65
                and (spread < 35 or texture < 14)
                and score.occupancy_score >= settings.occupancy_enter_threshold
            ):
                revised = 0.5
            else:
                continue
            if clipped or revised != score.occupancy_score:
                scores[slot_index] = replace(
                    score,
                    occupancy_score=revised,
                    quality_score=0.0 if clipped else score.quality_score,
                    fusion_source="texture_review",
                    texture=SlotTexture(
                        mean_gray=round(mean, 3),
                        contrast=round(contrast, 3),
                        local_contrast=round(detail, 3),
                    ),
                )
        return True

    def quality(self, frame: np.ndarray) -> FrameQuality:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # On an 8-bit frame the four-neighbor Laplacian lies in [-1020, 1020].
        # Accumulate E[x²] - E[x]² without allocating a full float64 frame.
        depth = cv2.CV_16S if gray.dtype == np.uint8 else cv2.CV_64F
        laplacian = cv2.Laplacian(gray, depth)
        mean_square = cv2.norm(laplacian, cv2.NORM_L2SQR) / laplacian.size
        blur_variance = max(0.0, mean_square - cv2.mean(laplacian)[0] ** 2)
        blur_score = min(blur_variance / 240.0, 1.0)

        brightness = cv2.mean(gray)[0] / 255.0
        brightness_score = max(0.0, 1.0 - abs(brightness - 0.5) * 1.4)
        return FrameQuality(
            blur_score=round(blur_score, 4),
            brightness_score=round(brightness_score, 4),
        )

    def score_slots(
        self,
        frame: np.ndarray,
        occupancy_mask: np.ndarray,
        slots: list[ParkingSlot],
        normalize: bool = False,
        detections: list[VehicleDetection] | None = None,
    ) -> list[SlotScore]:
        scores, _ = self._score_slots(
            frame, occupancy_mask, slots, normalize, detections, self.quality(frame)
        )
        return scores

    def _score_slots(
        self,
        frame: np.ndarray,
        occupancy_mask: np.ndarray,
        slots: list[ParkingSlot],
        normalize: bool,
        detections: list[VehicleDetection] | None,
        quality: FrameQuality,
    ) -> tuple[list[SlotScore], bool]:
        boxes = self._detection_regions(occupancy_mask.shape, detections)
        edges: list[float | None] = []
        matches: list[list[tuple[int, SlotDetectionMatch]]] = [[] for _ in boxes]
        for index, slot in enumerate(slots):
            region = self._slot_mask_region(occupancy_mask.shape, slot)
            if region is None:
                edges.append(None)
                continue

            rows = slice(region.y, region.y + region.height)
            cols = slice(region.x, region.x + region.width)
            foreground = cv2.bitwise_and(occupancy_mask[rows, cols], region.mask)
            edge = cv2.countNonZero(foreground) / region.pixels
            if normalize:
                edge = self._normalized_slot_score(
                    edge, frame[rows, cols], region.mask, region.pixels
                )
            edges.append(edge)
            for box_index, match in self._detection_matches(slot, region, boxes):
                matches[box_index].append((index, match))

        winners, disputed = self._associate_detections(matches, edges)
        scores: list[SlotScore] = []
        likely_occupied = matched = 0
        no_match = SlotDetectionMatch(0.0, 0.0, 0.0, False)
        for index, (slot, raw_edge) in enumerate(zip(slots, edges, strict=True)):
            if raw_edge is None:
                scores.append(SlotScore(slot.id, 0.5, 0.0, edge_score=0.5))
                continue
            edge = raw_edge
            if detections is None:
                scores.append(
                    SlotScore(slot.id, round(edge, 4), quality.quality_score, round(edge, 4))
                )
                continue

            match = winners.get(index, no_match)
            score, source = self._fuse_score(edge, match)
            ambiguous = index in disputed
            scores.append(
                SlotScore(
                    slot_id=slot.id,
                    occupancy_score=0.5 if ambiguous else round(score, 4),
                    quality_score=0.0 if ambiguous else quality.quality_score,
                    edge_score=round(edge, 4),
                    detection_overlap=round(match.slot_coverage, 4),
                    detection_confidence=round(match.confidence, 4),
                    fusion_source="ai_ambiguous" if ambiguous else source,
                )
            )
            if edge >= settings.occupancy_enter_threshold:
                likely_occupied += 1
                if match.slot_coverage >= self.fusion_config.free_overlap_threshold and (
                    match.center_inside_slot
                    or match.slot_coverage >= self.fusion_config.occupied_overlap_threshold * 0.5
                ):
                    matched += 1

        # Reuse the same visual scores and matches for the scene-level coverage check.
        under_covered = (
            likely_occupied > 0
            and likely_occupied / len(slots) >= settings.ai_empty_detector_edge_fallback_fraction
            and matched / likely_occupied < settings.ai_detector_slot_coverage_fallback_ratio
        )
        return scores, under_covered

    def _slot_mask_region(self, shape: tuple[int, ...], slot: ParkingSlot) -> SlotMaskRegion | None:
        height, width = shape[:2]
        # Reject implausible coordinates before converting them to OpenCV int32.
        if any(abs(p.x) > 4 * width or abs(p.y) > 4 * height for p in slot.polygon.points):
            return None
        points = np.array(
            [(round(point.x), round(point.y)) for point in slot.polygon.points],
            dtype=np.int32,
        )
        left, top, w, h = cv2.boundingRect(points)
        x, y = max(0, left), max(0, top)
        right, bottom = min(width, left + w), min(height, top + h)
        if right - x < 5 or bottom - y < 5 or cv2.contourArea(points) < 1:
            return None
        mask = np.zeros((bottom - y, right - x), dtype=np.uint8)
        # Let OpenCV clip edges. Clamping vertices distorts partially visible polygons.
        cv2.fillPoly(mask, [points], 255, offset=(-x, -y))
        pixels = cv2.countNonZero(mask)
        if pixels < 24 or pixels < 0.5 * cv2.contourArea(points):
            return None
        return SlotMaskRegion(x, y, right - x, bottom - y, mask, pixels)

    def parking_occupancy_mask(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 1)
        thresholded = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            25,
            16,
        )
        denoised = cv2.medianBlur(thresholded, 5)
        kernel = np.ones((3, 3), dtype=np.uint8)
        return cv2.dilate(denoised, kernel, iterations=1)

    def _normalized_slot_score(
        self,
        raw_score: float,
        frame: np.ndarray | None = None,
        slot_mask: np.ndarray | None = None,
        slot_pixels: int = 0,
    ) -> float:
        free_ratio = 0.10
        occupied_ratio = 0.22
        edge_score = min(max((raw_score - free_ratio) / (occupied_ratio - free_ratio), 0.0), 1.0)
        if frame is None or slot_mask is None or slot_pixels == 0:
            return edge_score

        visual_score = self._vehicle_body_score(frame, slot_mask)
        if visual_score <= 0.36:
            if edge_score <= 0.05 and visual_score >= 0.32:
                return 0.42
            return min(edge_score, visual_score)
        if visual_score >= 0.72:
            return min(max(visual_score, 0.15 * edge_score + 0.85 * visual_score), 1.0)
        return min(0.15 * edge_score + 0.85 * visual_score, 1.0)

    def _vehicle_body_score(self, frame: np.ndarray, slot_mask: np.ndarray) -> float:
        non_zero = cv2.findNonZero(slot_mask)
        if non_zero is None:
            return 0.0
        bbox = cv2.boundingRect(non_zero)
        x, y, width, height = bbox
        if width <= 4 or height <= 4:
            return 0.0

        frame_crop = frame[y : y + height, x : x + width]
        mask_crop = slot_mask[y : y + height, x : x + width]
        # Score the stall core, not the painted boundary. This prevents lane
        # markings, cracks, and neighboring vehicle spillover from merging
        # several stalls into one confident occupied column.
        erosion_x = max(5, min(24, int(width * 0.10)))
        erosion_y = max(5, min(18, int(height * 0.24)))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                erosion_x if erosion_x % 2 else erosion_x + 1,
                erosion_y if erosion_y % 2 else erosion_y + 1,
            ),
        )
        interior_mask = cv2.erode(mask_crop, kernel, iterations=1)
        interior_pixels = int(cv2.countNonZero(interior_mask))
        if interior_pixels < 24:
            interior_mask = mask_crop
            interior_pixels = int(cv2.countNonZero(interior_mask))
        if interior_pixels == 0:
            return 0.0

        gray = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        interior_values = gray[interior_mask > 0]
        interior_saturation = saturation[interior_mask > 0]
        median_gray = float(np.median(interior_values)) if interior_values.size else 128.0
        dark_pixel_ratio = float(np.mean(interior_values < 70.0)) if interior_values.size else 0.0
        bright_roof_ratio = (
            float(np.mean((interior_values > 205.0) & (interior_saturation < 72.0)))
            if interior_values.size
            else 0.0
        )
        gradient_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gradient_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(gradient_x * gradient_x + gradient_y * gradient_y)
        edge_p90 = (
            float(np.percentile(gradient_magnitude[interior_mask > 0], 90))
            if interior_values.size
            else 0.0
        )
        gray_std = float(np.std(interior_values)) if interior_values.size else 0.0

        dark_threshold = max(42.0, median_gray - 34.0)
        bright_threshold = min(230.0, max(186.0, median_gray + 48.0))
        dark_body = gray < dark_threshold
        bright_body = (gray > bright_threshold) & (saturation < 104)
        chromatic_body = (
            (saturation > 64)
            & (value > 35)
            & (value < 238)
            & (np.abs(gray.astype(np.int16) - int(median_gray)) > 22)
        )
        vehicle_like = cast(
            np.ndarray,
            (dark_body | bright_body | chromatic_body).astype(np.uint8) * 255,
        )
        vehicle_like = cast(np.ndarray, cv2.bitwise_and(vehicle_like, interior_mask))
        vehicle_like = cast(
            np.ndarray,
            cv2.morphologyEx(
                vehicle_like,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
                iterations=1,
            ),
        )
        vehicle_like = cast(
            np.ndarray,
            cv2.morphologyEx(
                vehicle_like,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
                iterations=1,
            ),
        )
        core_mask = self._slot_core_mask(interior_mask)
        core_pixels = int(cv2.countNonZero(core_mask))
        core_vehicle_pixels = (
            int(cv2.countNonZero(cv2.bitwise_and(vehicle_like, core_mask))) if core_pixels else 0
        )
        core_vehicle_ratio = core_vehicle_pixels / max(core_pixels, 1)

        evidence = self._vehicle_body_evidence(
            vehicle_like=vehicle_like,
            interior_pixels=interior_pixels,
            slot_width=width,
            slot_height=height,
        )
        edge_spillover_cap = self._edge_spillover_score_cap(
            vehicle_like=vehicle_like,
            interior_mask=interior_mask,
        )
        body_ratio = evidence.total_area / interior_pixels
        largest_ratio = evidence.largest_area / interior_pixels

        body_score = min(body_ratio / 0.34, 1.0)
        component_score = min(largest_ratio / 0.20, 1.0)
        score = max(body_score, component_score, evidence.shape_score)
        roof_score_applied = False
        bright_empty_pavement = False
        flat_dark_shadow = (
            median_gray < 72.0
            and dark_pixel_ratio >= 0.60
            and gray_std < 25.0
            and edge_p90 < 155.0
            and bright_roof_ratio < 0.01
        )
        if (
            evidence.roof_score > 0.0
            and not flat_dark_shadow
            and (dark_pixel_ratio >= 0.045 or median_gray < 170.0)
        ):
            score = max(score, evidence.roof_score)
            roof_score_applied = True
        if median_gray >= 205.0 and bright_roof_ratio >= 0.60:
            if gray_std >= 24.0 or edge_p90 >= 130.0 or dark_pixel_ratio >= 0.02:
                score = max(score, 0.82)
                roof_score_applied = True
            else:
                bright_empty_pavement = True
        elif (
            median_gray >= 175.0
            and bright_roof_ratio >= 0.08
            and dark_pixel_ratio >= 0.025
            and edge_p90 >= 155.0
        ):
            score = max(score, 0.74)
            roof_score_applied = True
        partial_vehicle_floor = (
            evidence.shape_score >= 0.42
            and edge_p90 >= 165.0
            and gray_std >= 32.0
            and (dark_pixel_ratio >= 0.16 or bright_roof_ratio >= 0.04 or largest_ratio >= 0.10)
        )
        if partial_vehicle_floor:
            score = max(score, 0.68)
        if not roof_score_applied and largest_ratio < 0.08 and not partial_vehicle_floor:
            score = min(score, 0.28)
        elif (
            not roof_score_applied
            and largest_ratio < 0.14
            and core_vehicle_ratio < 0.12
            and not partial_vehicle_floor
        ):
            score = min(score, 0.34)
        if core_vehicle_ratio < 0.035 and largest_ratio < 0.30 and not partial_vehicle_floor:
            score = min(score, 0.25)
        elif core_vehicle_ratio < 0.055 and largest_ratio < 0.22 and not partial_vehicle_floor:
            score = min(score, 0.34)
        if flat_dark_shadow:
            score = 0.34
        if bright_empty_pavement:
            score = min(score, 0.30)
        if edge_spillover_cap is not None:
            score = min(score, edge_spillover_cap)
        return round(score, 4)

    def _edge_spillover_score_cap(
        self,
        vehicle_like: np.ndarray,
        interior_mask: np.ndarray,
    ) -> float | None:
        """Cap scores caused by neighboring vehicles crossing a stall boundary."""
        non_zero = cv2.findNonZero(interior_mask)
        if non_zero is None:
            return None

        x, y, width, height = cv2.boundingRect(non_zero)
        if width <= 4 or height <= 4:
            return None

        top_ratio = self._masked_vehicle_ratio(
            vehicle_like,
            self._band_mask(interior_mask, x, y, width, height, 0.00, 0.38),
        )
        middle_ratio = self._masked_vehicle_ratio(
            vehicle_like,
            self._band_mask(interior_mask, x, y, width, height, 0.32, 0.68),
        )
        bottom_ratio = self._masked_vehicle_ratio(
            vehicle_like,
            self._band_mask(interior_mask, x, y, width, height, 0.62, 1.00),
        )

        largest = self._largest_component_bounds(vehicle_like)
        if largest is None:
            return None
        comp_x, comp_y, comp_width, comp_height, _ = largest
        rel_top = (comp_y - y) / height
        rel_bottom = (comp_y + comp_height - y) / height
        rel_height = comp_height / height
        touches_left = comp_x <= x + 2
        touches_right = comp_x + comp_width >= x + width - 2
        spans_width = touches_left and touches_right and comp_width / width >= 0.72

        top_only_spill = (
            spans_width and rel_top <= 0.08 and rel_height <= 0.56 and bottom_ratio <= 0.10
        )
        bottom_only_spill = (
            spans_width and rel_bottom >= 0.92 and rel_height <= 0.56 and top_ratio <= 0.10
        )
        if top_only_spill or bottom_only_spill:
            return 0.34

        edge_sandwich = top_ratio >= 0.40 and bottom_ratio >= 0.40 and middle_ratio <= 0.16
        if edge_sandwich:
            return 0.55
        return None

    def _band_mask(
        self,
        interior_mask: np.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
        start: float,
        end: float,
    ) -> np.ndarray:
        band = np.zeros_like(interior_mask)
        top = y + int(height * start)
        bottom = y + max(1, int(height * end))
        band[top:bottom, x : x + width] = 255
        return cast(np.ndarray, cv2.bitwise_and(band, interior_mask))

    def _masked_vehicle_ratio(self, vehicle_like: np.ndarray, mask: np.ndarray) -> float:
        pixels = int(cv2.countNonZero(mask))
        if pixels == 0:
            return 0.0
        return int(cv2.countNonZero(cv2.bitwise_and(vehicle_like, mask))) / pixels

    def _largest_component_bounds(
        self,
        vehicle_like: np.ndarray,
    ) -> tuple[int, int, int, int, int] | None:
        component_count, _, stats, _ = cv2.connectedComponentsWithStats(
            vehicle_like,
            connectivity=8,
        )
        largest: tuple[int, int, int, int, int] | None = None
        for label in range(1, component_count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if largest is not None and area <= largest[4]:
                continue
            largest = (
                int(stats[label, cv2.CC_STAT_LEFT]),
                int(stats[label, cv2.CC_STAT_TOP]),
                int(stats[label, cv2.CC_STAT_WIDTH]),
                int(stats[label, cv2.CC_STAT_HEIGHT]),
                area,
            )
        return largest

    def _slot_core_mask(self, interior_mask: np.ndarray) -> np.ndarray:
        non_zero = cv2.findNonZero(interior_mask)
        if non_zero is None:
            return interior_mask
        x, y, width, height = cv2.boundingRect(non_zero)
        core = np.zeros_like(interior_mask)
        inset_x = max(3, int(width * 0.14))
        inset_y = max(3, int(height * 0.30))
        left = min(x + inset_x, x + width - 1)
        right = max(left + 1, x + width - inset_x)
        top = min(y + inset_y, y + height - 1)
        bottom = max(top + 1, y + height - inset_y)
        core[top:bottom, left:right] = 255
        return cast(np.ndarray, cv2.bitwise_and(core, interior_mask))

    def _vehicle_body_evidence(
        self,
        vehicle_like: np.ndarray,
        interior_pixels: int,
        slot_width: int,
        slot_height: int,
    ) -> VehicleBodyEvidence:
        component_count, _, stats, _ = cv2.connectedComponentsWithStats(
            vehicle_like,
            connectivity=8,
        )
        total_area = 0
        largest_area = 0
        shape_score = 0.0
        roof_score = 0.0
        min_area = max(70, int(interior_pixels * 0.065))
        for label in range(1, component_count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            width = int(stats[label, cv2.CC_STAT_WIDTH])
            height = int(stats[label, cv2.CC_STAT_HEIGHT])
            if width <= 0 or height <= 0:
                continue
            area_ratio = area / interior_pixels
            fill_ratio = area / max(width * height, 1)
            major_extent = width / slot_width if slot_width >= slot_height else height / slot_height
            minor_extent = height / slot_height if slot_width >= slot_height else width / slot_width
            aspect = max(width / height, height / width)
            roof_candidate = (
                area_ratio >= 0.105
                and fill_ratio >= 0.42
                and major_extent >= 0.45
                and minor_extent >= 0.30
                and (area_ratio >= 0.14 or fill_ratio >= 0.58)
            )
            if minor_extent < 0.18:
                continue
            if minor_extent < 0.26 and area_ratio < 0.35:
                continue
            if aspect > 5.4 and area_ratio < 0.28 and not roof_candidate:
                continue
            if (
                fill_ratio < 0.30
                and area_ratio < 0.34
                and major_extent > 0.90
                and minor_extent > 0.90
            ):
                continue
            if fill_ratio < 0.18 and area_ratio < 0.30:
                continue
            total_area += area
            largest_area = max(largest_area, area)
            shape_score = max(
                shape_score,
                min(major_extent / 0.50, 1.0)
                * min(minor_extent / 0.42, 1.0)
                * min(fill_ratio / 0.34, 1.0),
            )
            if roof_candidate:
                roof_score = max(
                    roof_score,
                    min(0.94, 0.62 + min(area_ratio / 0.22, 1.0) * 0.18)
                    * min(fill_ratio / 0.52, 1.0),
                )
        return VehicleBodyEvidence(
            total_area=total_area,
            largest_area=largest_area,
            shape_score=shape_score,
            roof_score=roof_score,
        )

    def _detection_regions(
        self, shape: tuple[int, ...], detections: list[VehicleDetection] | None
    ) -> list[DetectionRegion]:
        height, width = shape[:2]
        boxes: list[DetectionRegion] = []
        for detection in detections or []:
            if detection.confidence < self.fusion_config.detection_min_confidence:
                continue
            if detection.class_name.lower() not in VEHICLE_CLASS_NAMES:
                continue

            box = detection.bbox
            x1, y1 = max(0, round(box.x1)), max(0, round(box.y1))
            x2, y2 = min(width - 1, round(box.x2)), min(height - 1, round(box.y2))
            if x2 <= x1 or y2 <= y1:
                continue
            # OpenCV rectangles include the last pixel. Store half-open slice bounds.
            boxes.append(
                DetectionRegion(
                    x1,
                    y1,
                    x2 + 1,
                    y2 + 1,
                    (x2 - x1 + 1) * (y2 - y1 + 1),
                    detection.confidence,
                    self._detection_anchor_points(x1, y1, x2, y2),
                )
            )
        return boxes

    def _fuse_score(
        self, edge_score: float, match: SlotDetectionMatch
    ) -> tuple[float, FusionSource]:
        if match.slot_coverage >= self.fusion_config.occupied_overlap_threshold:
            return self._occupied_score(edge_score, match), "ai_occupied"

        if match.slot_coverage < self.fusion_config.free_overlap_threshold:
            return min(edge_score, self.fusion_config.no_detection_score_cap), "ai_suppressed"

        weight = self._smoothstep(
            (match.slot_coverage - self.fusion_config.free_overlap_threshold)
            / (
                self.fusion_config.occupied_overlap_threshold
                - self.fusion_config.free_overlap_threshold
            )
        )
        low_score = min(edge_score, self.fusion_config.no_detection_score_cap)
        high_score = max(
            self.fusion_config.marginal_occupied_score_floor,
            edge_score,
            min(match.confidence, 1.0),
        )
        score = (1.0 - weight) * low_score + weight * high_score
        if self._is_probable_spillover(match):
            score = min(score, self.fusion_config.spillover_score_cap)
        return score, "ai_marginal"

    def _detection_matches(
        self, slot: ParkingSlot, region: SlotMaskRegion, boxes: list[DetectionRegion]
    ) -> Iterator[tuple[int, SlotDetectionMatch]]:
        for index, box in enumerate(boxes):
            # A rectangular detection is all foreground inside its bounds. Only
            # touch the overlapping slice of this stall's mask, never a frame-sized mask.
            left = max(0, box.left - region.x)
            right = min(region.width, box.right - region.x)
            if right <= left:
                continue
            top = max(0, box.top - region.y)
            bottom = min(region.height, box.bottom - region.y)
            if bottom <= top:
                continue
            overlap = cv2.countNonZero(region.mask[top:bottom, left:right])
            if not overlap:
                continue
            yield (
                index,
                SlotDetectionMatch(
                    slot_coverage=overlap / region.pixels,
                    bbox_coverage=overlap / box.pixels,
                    confidence=box.confidence,
                    center_inside_slot=any(
                        point_in_polygon(point, slot.polygon) for point in box.anchor_points
                    ),
                ),
            )

    def _associate_detections(
        self,
        matches: list[list[tuple[int, SlotDetectionMatch]]],
        edges: list[float | None],
    ) -> tuple[dict[int, SlotDetectionMatch], set[int]]:
        """One box can support at most one positive. Keep losing evidence for review."""
        strongest: dict[int, SlotDetectionMatch] = {}
        owners: dict[int, SlotDetectionMatch] = {}
        disputed: set[int] = set()
        for overlaps in matches:
            candidates = []
            for index, match in overlaps:
                strength = self._match_strength(match)
                if index not in strongest or strength > self._match_strength(strongest[index]):
                    strongest[index] = match
                edge = edges[index]
                if (
                    edge is not None
                    and self._fuse_score(edge, match)[0] >= settings.occupancy_enter_threshold
                ):
                    candidates.append((strength, index, match))
            if not candidates:
                continue
            candidates.sort(key=lambda item: item[0], reverse=True)
            strength, index, match = candidates[0]
            if len(candidates) > 1:
                disputed.update(i for _, i, _ in candidates)
                if strength - candidates[1][0] <= self.fusion_config.assignment_margin:
                    continue
            if index not in owners or strength > self._match_strength(owners[index]):
                owners[index] = match
        # A separate vehicle can still explain the neighbor's occupancy.
        strongest.update(owners)
        return strongest, disputed.difference(owners)

    def _occupied_score(self, edge_score: float, match: SlotDetectionMatch) -> float:
        score = max(
            self.fusion_config.occupied_score_floor,
            edge_score,
            match.confidence,
        )
        if self._is_probable_spillover(match):
            return min(score, self.fusion_config.spillover_score_cap)
        return min(score, 1.0)

    def _detection_anchor_points(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> tuple[Point, ...]:
        width = x2 - x1
        height = y2 - y1
        center_x = x1 + width * 0.5
        center_y = y1 + height * 0.5
        return (
            Point(x=center_x, y=center_y),
            Point(x=center_x, y=y1 + height * 0.72),
            Point(x=x1 + width * 0.35, y=center_y),
            Point(x=x1 + width * 0.65, y=center_y),
        )

    def _is_probable_spillover(self, match: SlotDetectionMatch) -> bool:
        return (
            not match.center_inside_slot
            and match.bbox_coverage < self.fusion_config.spillover_bbox_share_threshold
        )

    def _match_strength(self, match: SlotDetectionMatch) -> float:
        center_bonus = 0.08 if match.center_inside_slot else 0.0
        return (
            match.slot_coverage * 0.62
            + match.bbox_coverage * 0.25
            + match.confidence * 0.05
            + center_bonus
        )

    def _smoothstep(self, value: float) -> float:
        clipped = min(max(value, 0.0), 1.0)
        return clipped * clipped * (3.0 - 2.0 * clipped)
