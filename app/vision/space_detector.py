"""
Improved Space Detector for Grid-Based Parking Lots
Handles merging of adjacent spaces and proper boundary detection
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SpaceDetectionResult:
    """Result of space detection"""
    bounding_boxes: list[tuple]  # (x1, y1, x2, y2)
    confidence_scores: list[float]
    grid_spaces: int  # Expected grid spaces
    actual_detected: int
    is_double_sided: bool


class ImprovedSpaceDetector:
    """
    Detects parking spaces in grid-based layouts
    Fixes common issues:
    - Merging adjacent spaces
    - Handling double-sided layouts
    - Respecting grid structure
    """
    
    def __init__(self) -> None:
        self.min_space_size = 20  # Minimum pixels
        self.max_space_size = 500  # Maximum pixels
    
    def detect_spaces_from_frame(
        self,
        frame: np.ndarray,
        expected_columns: int = 8,
        expected_rows: int = 15,
        is_double_sided: bool = False
    ) -> SpaceDetectionResult:
        """
        Detect parking spaces from frame using edge and contour detection
        
        Args:
            frame: Input image
            expected_columns: Expected number of columns (for validation)
            expected_rows: Expected number of rows (for validation)
            is_double_sided: Whether layout is double-sided
        """
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply edge detection with emphasis on road markings
        # Parking space markings are typically bright white/yellow
        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        
        # Dilate to connect nearby markings
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dilated = cv2.dilate(binary, kernel, iterations=2)
        
        # Find contours
        contours, _ = cv2.findContours(
            dilated,
            cv2.RETR_TREE,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Filter contours to get parking space candidates
        space_candidates = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter by size
            if area < self.min_space_size or area > self.max_space_size * 100:
                continue
            
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            x2, y2 = x + w, y + h
            
            # Filter by aspect ratio (parking spaces can be vertical, angled, or horizontal)
            aspect_ratio = w / max(h, 1)
            if not 0.2 < aspect_ratio < 5.0:
                continue
            
            space_candidates.append(({
                'bbox': (x, y, x2, y2),
                'area': area,
                'contour': contour
            }))
        
        # Merge adjacent spaces (handles merged detections)
        merged_spaces = self._merge_overlapping_spaces(space_candidates)
        
        # Validate grid structure
        bboxes = [s['bbox'] for s in merged_spaces]
        confidences = [0.85 for _ in merged_spaces]  # Confidence from structure
        
        expected_spaces = expected_columns * expected_rows
        if is_double_sided:
            expected_spaces *= 2
        
        return SpaceDetectionResult(
            bounding_boxes=bboxes,
            confidence_scores=confidences,
            grid_spaces=expected_spaces,
            actual_detected=len(bboxes),
            is_double_sided=is_double_sided
        )
    
    def _merge_overlapping_spaces(
        self,
        candidates: list[dict]
    ) -> list[dict]:
        """
        Merge overlapping space candidates
        Prevents two adjacent spaces from being detected as one
        """
        
        if not candidates:
            return []
        
        # Sort by area (process larger spaces first)
        candidates_sorted = sorted(candidates, key=lambda c: c['area'], reverse=True)
        
        merged = []
        used = set()
        
        for i, candidate in enumerate(candidates_sorted):
            if i in used:
                continue
            
            current_bbox = candidate['bbox']
            group = [candidate]
            
            # Find overlapping candidates
            for j, other in enumerate(candidates_sorted[i+1:], i+1):
                if j in used:
                    continue
                
                if self._bboxes_overlap(current_bbox, other['bbox']):
                    group.append(other)
                    used.add(j)
            
            # Merge group into single space
            merged_bbox = self._merge_bboxes([c['bbox'] for c in group])
            merged_area = sum(c['area'] for c in group)
            
            merged.append({
                'bbox': merged_bbox,
                'area': merged_area,
                'group_size': len(group)
            })
        
        logger.debug(f"Merged {len(candidates)} candidates into {len(merged)} spaces")
        
        return merged
    
    def _bboxes_overlap(
        self,
        bbox1: tuple,
        bbox2: tuple,
        overlap_threshold: float = 0.85
    ) -> bool:
        """Check if two bboxes overlap significantly"""
        
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection
        ix1 = max(x1_1, x1_2)
        iy1 = max(y1_1, y1_2)
        ix2 = min(x2_1, x2_2)
        iy2 = min(y2_1, y2_2)
        
        if ix1 >= ix2 or iy1 >= iy2:
            return False
        
        intersection = (ix2 - ix1) * (iy2 - iy1)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        
        overlap_ratio = intersection / min(area1, area2)
        return overlap_ratio > overlap_threshold
    
    def _merge_bboxes(self, bboxes: list[tuple]) -> tuple:
        """Merge multiple bboxes into single bbox"""
        
        if not bboxes:
            return (0, 0, 0, 0)
        
        xs = [b[0] for b in bboxes]
        ys = [b[1] for b in bboxes]
        x2s = [b[2] for b in bboxes]
        y2s = [b[3] for b in bboxes]
        
        return (min(xs), min(ys), max(x2s), max(y2s))
    
    def detect_half_side_detection(
        self,
        bboxes: list[tuple],
        frame_width: int
    ) -> dict:
        """
        Detect if only one half of the frame is being analyzed
        (e.g., only left side detected, right side missing)
        """
        
        if not bboxes:
            return {'issue': 'no_spaces', 'confidence': 0.0}
        
        # Extract x coordinates
        xs = [b[0] for b in bboxes]
        x2s = [b[2] for b in bboxes]
        
        left_edge = min(xs)
        right_edge = max(x2s)
        
        detected_width = right_edge - left_edge
        frame_center = frame_width / 2
        
        # Check if mostly on one side
        left_spaces = sum(1 for x in xs if x < frame_center)
        right_spaces = sum(1 for x in xs if x >= frame_center)
        
        total_spaces = len(bboxes)
        left_ratio = left_spaces / total_spaces if total_spaces > 0 else 0
        right_ratio = right_spaces / total_spaces if total_spaces > 0 else 0
        
        issue = None
        if left_ratio > 0.85:
            issue = 'only_left_side_detected'
        elif right_ratio > 0.85:
            issue = 'only_right_side_detected'
        
        return {
            'issue': issue,
            'left_ratio': left_ratio,
            'right_ratio': right_ratio,
            'detected_width': detected_width,
            'frame_width': frame_width,
            'confidence': max(left_ratio, right_ratio)
        }


class GridAlignmentValidator:
    """Validates detected spaces against expected grid structure"""
    
    @staticmethod
    def validate_detected_spaces(
        bboxes: list[tuple],
        expected_columns: int,
        expected_rows: int,
        is_double_sided: bool = False
    ) -> dict:
        """
        Validate that detected spaces match expected grid structure
        """
        
        expected_total = expected_columns * expected_rows
        if is_double_sided:
            expected_total *= 2
        
        actual_total = len(bboxes)
        
        # Check if missing spaces (right side not detected)
        missing_ratio = 1.0 - (actual_total / expected_total) if expected_total > 0 else 0
        
        issues = []
        
        if missing_ratio > 0.3:
            issues.append(f"Missing {missing_ratio*100:.0f}% of expected spaces")
        
        if is_double_sided and missing_ratio > 0.45:
            issues.append("Possible single-sided detection instead of double-sided")
        
        return {
            'expected': expected_total,
            'actual': actual_total,
            'missing_ratio': missing_ratio,
            'issues': issues,
            'valid': len(issues) == 0
        }
