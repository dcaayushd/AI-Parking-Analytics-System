"""
Advanced Vehicle Detection & Parking Space Analysis Engine
Combines multi-model detection, spatial reasoning, vehicle sizing, and temporal coherence
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import NamedTuple

import cv2
import numpy as np
from scipy.spatial import distance
from scipy.optimize import linear_sum_assignment

from app.models import ParkingSlot
from app.vision.calibration import ImagePoint

logger = logging.getLogger(__name__)


class VehicleMetrics(NamedTuple):
    """Comprehensive vehicle metrics"""
    bbox_area: float
    bbox_aspect_ratio: float
    contour_area: float | None
    contour_convexity: float | None
    edge_density: float
    color_variance: float
    shadows_detected: int


@dataclass(frozen=True)
class EnhancedDetection:
    """Detection with comprehensive metadata"""
    class_name: str
    confidence: float  # Multi-model confidence (0-1)
    bbox_xyxy: tuple[float, float, float, float]
    centroid: tuple[float, float]
    vehicle_metrics: VehicleMetrics
    track_id: int | None = None
    observed_at: datetime = field(default_factory=datetime.now)
    model_version: str = "vision-ensemble-v2"
    multi_model_agree: bool = True
    

@dataclass(frozen=True)
class SpaceGeometry:
    """Analyzed parking space geometry"""
    slot_id: str
    polygon_points: list[ImagePoint]
    area_pixels: float
    aspect_ratio: float
    orientation_angle: float
    bounding_box: tuple[float, float, float, float]
    center: tuple[float, float]
    expected_vehicle_area_range: tuple[float, float]  # min, max expected area


@dataclass(frozen=True)
class VehicleSpaceMatch:
    """Result of matching vehicle to parking space"""
    slot_id: str
    vehicle_bbox: tuple[float, float, float, float]
    match_score: float  # 0-1, how well vehicle fits in space
    space_coverage: float  # % of space covered by vehicle
    vehicle_position: str  # "centered", "off-center", "outside"
    confidence_factors: dict[str, float]  # explainability


class SpatialReasoner:
    """Intelligent spatial analysis of vehicles and parking spaces"""
    
    def __init__(self):
        self.vehicle_size_history: dict[int, list[float]] = {}  # track_id -> [areas]
        
    def analyze_space_geometry(self, slot: ParkingSlot) -> SpaceGeometry:
        """Compute detailed geometry of parking space"""
        points = slot.polygon.points
        xs = [p.x for p in points]
        ys = [p.y for p in points]
        
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        width = x_max - x_min
        height = y_max - y_min
        
        # Calculate area and aspect ratio
        polygon = np.array([[p.x, p.y] for p in points], dtype=np.float32)
        area = cv2.contourArea(polygon)
        aspect_ratio = width / max(height, 1.0)
        
        # Estimate orientation
        rect = cv2.minAreaRect(polygon.astype(np.int32))
        angle = rect[2]
        
        # Expected vehicle area (typical car in parking space)
        # Assuming typical parking space ~2.5m x 5m, typical car ~1.8m x 4.5m
        # Vehicle should occupy 60-85% of space
        min_vehicle_area = area * 0.5  # conservative lower bound
        max_vehicle_area = area * 0.95  # upper bound
        
        center_x = sum(xs) / len(xs)
        center_y = sum(ys) / len(ys)
        
        return SpaceGeometry(
            slot_id=slot.id,
            polygon_points=list(points),
            area_pixels=area,
            aspect_ratio=aspect_ratio,
            orientation_angle=angle,
            bounding_box=(x_min, y_min, x_max, y_max),
            center=(center_x, center_y),
            expected_vehicle_area_range=(min_vehicle_area, max_vehicle_area)
        )
    
    def match_vehicle_to_space(
        self,
        detection: EnhancedDetection,
        space_geometry: SpaceGeometry,
        frame: np.ndarray
    ) -> VehicleSpaceMatch:
        """Intelligent matching of detected vehicle to parking space"""
        
        x1, y1, x2, y2 = detection.bbox_xyxy
        vehicle_area = (x2 - x1) * (y2 - y1)
        vehicle_center = detection.centroid
        
        # Confidence factors (weighted scoring)
        factors = {}
        
        # 1. Area match (is vehicle realistic for this space?)
        min_expected, max_expected = space_geometry.expected_vehicle_area_range
        if min_expected <= vehicle_area <= max_expected:
            area_match = 1.0
        elif vehicle_area < min_expected:
            area_match = max(0.0, vehicle_area / min_expected)  # smaller than expected
        else:
            area_match = max(0.0, 1.0 - (vehicle_area - max_expected) / max_expected)
        factors['area_match'] = area_match
        
        # 2. Spatial positioning (is vehicle roughly in the space?)
        sx1, sy1, sx2, sy2 = space_geometry.bounding_box
        
        # Calculate intersection
        ix1 = max(x1, sx1)
        iy1 = max(y1, sy1)
        ix2 = min(x2, sx2)
        iy2 = min(y2, sy2)
        
        if ix1 < ix2 and iy1 < iy2:
            intersection_area = (ix2 - ix1) * (iy2 - iy1)
            space_coverage = intersection_area / vehicle_area
            overlap_score = min(space_coverage, 1.0)
        else:
            overlap_score = 0.0
            space_coverage = 0.0
        
        factors['overlap_score'] = overlap_score
        
        # 3. Center proximity
        space_center = space_geometry.center
        dist_to_center = distance.euclidean(vehicle_center, space_center)
        space_diagonal = np.sqrt(
            (sx2 - sx1) ** 2 + (sy2 - sy1) ** 2
        )
        center_proximity = max(0.0, 1.0 - (dist_to_center / space_diagonal))
        factors['center_proximity'] = center_proximity
        
        # 4. Vehicle positioning quality
        if overlap_score > 0.8 and abs(dist_to_center) < space_diagonal / 2:
            position = "centered"
            position_score = 1.0
        elif overlap_score > 0.5:
            position = "off-center"
            position_score = 0.7
        else:
            position = "outside"
            position_score = 0.0
        
        factors['position_score'] = position_score
        
        # 5. Aspect ratio consistency
        vehicle_bbox_ratio = (x2 - x1) / max(y2 - y1, 1.0)
        space_aspect = space_geometry.aspect_ratio
        aspect_consistency = 1.0 - abs(vehicle_bbox_ratio - space_aspect) / max(space_aspect, 1.0)
        aspect_consistency = max(0.0, min(aspect_consistency, 1.0))
        factors['aspect_consistency'] = aspect_consistency
        
        # Weighted overall score
        weights = {
            'area_match': 0.25,
            'overlap_score': 0.30,
            'center_proximity': 0.20,
            'position_score': 0.15,
            'aspect_consistency': 0.10,
        }
        
        match_score = sum(factors[k] * weights[k] for k in weights)
        
        return VehicleSpaceMatch(
            slot_id=space_geometry.slot_id,
            vehicle_bbox=detection.bbox_xyxy,
            match_score=match_score,
            space_coverage=space_coverage if overlap_score > 0 else 0.0,
            vehicle_position=position,
            confidence_factors=factors
        )


class VehicleMetricsExtractor:
    """Extracts detailed vehicle metrics from detection and frame"""
    
    @staticmethod
    def extract_metrics(
        frame: np.ndarray,
        detection: EnhancedDetection
    ) -> VehicleMetrics:
        """Extract comprehensive vehicle metrics"""
        
        x1, y1, x2, y2 = map(int, detection.bbox_xyxy)
        x1, y1 = max(0, x1), max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)
        
        region = frame[y1:y2, x1:x2]
        
        # Basic bbox metrics
        bbox_area = (x2 - x1) * (y2 - y1)
        bbox_aspect_ratio = (x2 - x1) / max(y2 - y1, 1.0)
        
        # Contour analysis
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if len(region.shape) == 3 else region
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            contour_area = float(cv2.contourArea(largest_contour))
            
            # Convexity (how "vehicle-like" the shape is)
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)
            convexity = contour_area / max(hull_area, 1.0)
        else:
            contour_area = None
            convexity = None
        
        # Edge density (presence of vehicle features)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float(np.sum(edges) / (edges.size * 255.0))
        
        # Color variance (vehicles have distinct colors vs empty spaces)
        if len(region.shape) == 3:
            hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
            color_variance = float(np.var(hsv[:, :, 0]))  # Hue variance
        else:
            color_variance = 0.0
        
        # Shadow detection (underneath vehicles)
        shadows = VehicleMetricsExtractor._detect_shadows(region)
        
        return VehicleMetrics(
            bbox_area=bbox_area,
            bbox_aspect_ratio=bbox_aspect_ratio,
            contour_area=contour_area,
            contour_convexity=convexity,
            edge_density=edge_density,
            color_variance=color_variance,
            shadows_detected=shadows
        )
    
    @staticmethod
    def _detect_shadows(region: np.ndarray) -> int:
        """Detect shadow regions (indicator of vehicle presence)"""
        if len(region.shape) != 3:
            return 0
        
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        # Low value (dark) pixels likely shadows
        shadow_mask = hsv[:, :, 2] < 100
        return int(np.sum(shadow_mask))


class MultiModelEnsemble:
    """Combines multiple detection models for robust consensus"""
    
    def __init__(self):
        self.model_weights = {
            'yolov8': 0.4,
            'yolov5': 0.3,
            'faster_rcnn': 0.3,
        }
    
    def ensemble_detection(
        self,
        detections: dict[str, list[dict]],
        agreement_threshold: float = 0.5
    ) -> list[EnhancedDetection]:
        """Combine detections from multiple models"""
        
        if not detections:
            return []
        
        # Parse model detections
        all_bboxes = []
        for model_name, model_dets in detections.items():
            weight = self.model_weights.get(model_name, 0.0)
            for det in model_dets:
                all_bboxes.append({
                    'bbox': det['bbox'],
                    'confidence': det['confidence'] * weight,
                    'model': model_name
                })
        
        if not all_bboxes:
            return []
        
        # NMS to remove duplicates
        enhanced_detections = []
        used = set()
        
        for i, det1 in enumerate(all_bboxes):
            if i in used:
                continue
            
            # Find all similar detections (multi-model agreement)
            similar = [det1]
            for j, det2 in enumerate(all_bboxes[i+1:], i+1):
                if j in used:
                    continue
                iou = MultiModelEnsemble._compute_iou(det1['bbox'], det2['bbox'])
                if iou > agreement_threshold:
                    similar.append(det2)
                    used.add(j)
            
            # Consensus bbox and confidence
            final_bbox = MultiModelEnsemble._consensus_bbox([d['bbox'] for d in similar])
            final_confidence = np.mean([d['confidence'] for d in similar])
            multi_model_agree = len(similar) > 1
            
            # Create enhanced detection (without metrics for now)
            x1, y1, x2, y2 = final_bbox
            centroid = ((x1 + x2) / 2, (y1 + y2) / 2)
            
            dummy_metrics = VehicleMetrics(
                bbox_area=(x2-x1)*(y2-y1),
                bbox_aspect_ratio=(x2-x1)/(y2-y1),
                contour_area=None,
                contour_convexity=None,
                edge_density=0.0,
                color_variance=0.0,
                shadows_detected=0
            )
            
            enhanced_detections.append(EnhancedDetection(
                class_name='vehicle',
                confidence=final_confidence,
                bbox_xyxy=final_bbox,
                centroid=centroid,
                vehicle_metrics=dummy_metrics,
                multi_model_agree=multi_model_agree
            ))
            used.add(i)
        
        return enhanced_detections
    
    @staticmethod
    def _compute_iou(bbox1: tuple, bbox2: tuple) -> float:
        """Compute Intersection over Union"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        ix1 = max(x1_1, x1_2)
        iy1 = max(y1_1, y1_2)
        ix2 = min(x2_1, x2_2)
        iy2 = min(y2_1, y2_2)
        
        if ix1 >= ix2 or iy1 >= iy2:
            return 0.0
        
        intersection = (ix2 - ix1) * (iy2 - iy1)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / max(union, 1.0)
    
    @staticmethod
    def _consensus_bbox(bboxes: list[tuple]) -> tuple:
        """Average bboxes for consensus"""
        xs = [b[0] for b in bboxes]
        ys = [b[1] for b in bboxes]
        x2s = [b[2] for b in bboxes]
        y2s = [b[3] for b in bboxes]
        
        return (
            np.mean(xs),
            np.mean(ys),
            np.mean(x2s),
            np.mean(y2s)
        )


class TemporalCoherence:
    """Ensures consistency across frames using tracking"""
    
    def __init__(self, max_track_age: int = 30):
        self.max_track_age = max_track_age
        self.next_track_id = 0
        self.active_tracks: dict[int, TemporalCoherence.TrackState] = {}
    
    @dataclass
    class TrackState:
        track_id: int
        last_bbox: tuple
        slot_id: str | None
        confidence_history: list[float] = field(default_factory=list)
        age: int = 0
        
    def update_tracks(
        self,
        detections: list[EnhancedDetection],
        frame_num: int
    ) -> dict[int, str | None]:  # track_id -> slot_id
        """Update tracks and return track_id -> slot_id mapping"""
        
        if not detections and not self.active_tracks:
            return {}
        
        # Hungarian algorithm for assignment
        if self.active_tracks and detections:
            cost_matrix = self._compute_cost_matrix(detections)
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
        else:
            row_ind, col_ind = [], []
        
        matched_detections = set(col_ind)
        assignment = {}
        
        # Update matched tracks
        for track_idx, det_idx in zip(row_ind, col_ind):
            track_id = list(self.active_tracks.keys())[track_idx]
            det = detections[det_idx]
            
            self.active_tracks[track_id].last_bbox = det.bbox_xyxy
            self.active_tracks[track_id].confidence_history.append(det.confidence)
            self.active_tracks[track_id].age += 1
            
            assignment[track_id] = self.active_tracks[track_id].slot_id
        
        # Create new tracks for unmatched detections
        for det_idx, det in enumerate(detections):
            if det_idx not in matched_detections:
                track_id = self.next_track_id
                self.next_track_id += 1
                
                self.active_tracks[track_id] = self.TrackState(
                    track_id=track_id,
                    last_bbox=det.bbox_xyxy,
                    slot_id=None,
                    confidence_history=[det.confidence]
                )
                assignment[track_id] = None
        
        # Remove old tracks
        to_remove = [
            tid for tid, track in self.active_tracks.items()
            if track.age > self.max_track_age
        ]
        for tid in to_remove:
            del self.active_tracks[tid]
        
        return assignment
    
    def _compute_cost_matrix(
        self,
        detections: list[EnhancedDetection]
    ) -> np.ndarray:
        """Cost matrix for Hungarian matching (IoU-based)"""
        
        tracks_list = list(self.active_tracks.values())
        cost_matrix = np.zeros((len(tracks_list), len(detections)))
        
        for i, track in enumerate(tracks_list):
            for j, det in enumerate(detections):
                iou = self._compute_iou(track.last_bbox, det.bbox_xyxy)
                cost_matrix[i, j] = 1.0 - iou  # Cost is inverse of IoU
        
        return cost_matrix
    
    @staticmethod
    def _compute_iou(bbox1: tuple, bbox2: tuple) -> float:
        """Compute IOU between two boxes"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        ix1 = max(x1_1, x1_2)
        iy1 = max(y1_1, y1_2)
        ix2 = min(x2_1, x2_2)
        iy2 = min(y2_1, y2_2)
        
        if ix1 >= ix2 or iy1 >= iy2:
            return 0.0
        
        intersection = (ix2 - ix1) * (iy2 - iy1)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / max(union, 1.0)


class IntelligentOccupancyEngine:
    """Advanced occupancy determination combining multiple signals"""
    
    def __init__(
        self,
        enter_threshold: float = 0.65,
        exit_threshold: float = 0.35,
        confidence_decay: float = 0.95
    ):
        self.enter_threshold = enter_threshold
        self.exit_threshold = exit_threshold
        self.confidence_decay = confidence_decay  # For age-weighting
        self._states: dict[str, dict] = {}  # slot_id -> state data
    
    def update_from_detections(
        self,
        slot_id: str,
        matches: list[VehicleSpaceMatch],
        frame_age_seconds: float
    ) -> tuple[str, float]:  # (state, confidence)
        """Update occupancy based on vehicle-to-space matching"""
        
        if not matches:
            # No vehicle detected in this space
            return self._transition_to_free(slot_id, frame_age_seconds)
        
        # Use best match
        best_match = max(matches, key=lambda m: m.match_score)
        
        if best_match.match_score < 0.3:
            # Poor quality match, treat as uncertain
            return self._transition_to_unknown(slot_id, frame_age_seconds)
        
        # Strong match -> vehicle in space
        return self._transition_to_occupied(slot_id, best_match.match_score, frame_age_seconds)
    
    def _transition_to_occupied(
        self,
        slot_id: str,
        match_score: float,
        frame_age_seconds: float
    ) -> tuple[str, float]:
        """Transition to occupied state"""
        
        current = self._states.get(slot_id, {'state': 'unknown', 'confidence': 0.5})
        
        # Boost confidence if already occupied (consistency)
        if current['state'] == 'occupied':
            confidence = min(0.99, match_score * 0.9 + current['confidence'] * 0.1)
        else:
            confidence = match_score
        
        self._states[slot_id] = {
            'state': 'occupied',
            'confidence': confidence,
            'last_update': datetime.now(),
            'match_score': match_score
        }
        
        return 'occupied', confidence
    
    def _transition_to_free(
        self,
        slot_id: str,
        frame_age_seconds: float
    ) -> tuple[str, float]:
        """Transition to free state"""
        
        current = self._states.get(slot_id, {'state': 'unknown', 'confidence': 0.5})
        
        # Require hysteresis to prevent flickering
        if current['state'] == 'occupied':
            if current.get('frames_free', 0) < 3:
                # Not enough free frames yet
                self._states[slot_id]['frames_free'] = current.get('frames_free', 0) + 1
                return current['state'], current['confidence'] * 0.95
        
        self._states[slot_id] = {
            'state': 'free',
            'confidence': 0.95,
            'last_update': datetime.now(),
            'frames_free': 0
        }
        
        return 'free', 0.95
    
    def _transition_to_unknown(
        self,
        slot_id: str,
        frame_age_seconds: float
    ) -> tuple[str, float]:
        """Transition to unknown state"""
        
        return 'unknown', 0.3
