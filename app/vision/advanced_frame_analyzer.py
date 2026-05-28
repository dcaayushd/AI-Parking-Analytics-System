"""
Advanced Frame Analysis Pipeline
Integrates intelligent detection, spatial reasoning, and occupancy determination
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from app.models import ParkingSlot
from app.vision.intelligent_engine import (
    EnhancedDetection,
    IntelligentOccupancyEngine,
    SpatialReasoner,
    TemporalCoherence,
    VehicleMetricsExtractor,
)

logger = logging.getLogger(__name__)


@dataclass
class AdvancedSlotAnalysis:
    """Comprehensive analysis of a parking slot"""
    slot_id: str
    occupancy_state: str  # occupied | free | unknown
    confidence: float
    match_quality: float  # 0-1, how well detection matches space
    vehicle_size_match: float  # 0-1, how realistic vehicle size is
    temporal_consistency: float  # 0-1, agreement with history
    debug_info: dict


class AdvancedFrameAnalyzer:
    """Enhanced frame analysis with intelligent reasoning"""
    
    def __init__(self, max_track_age: int = 30):
        self.spatial_reasoner = SpatialReasoner()
        self.temporal_tracker = TemporalCoherence(max_track_age=max_track_age)
        self.occupancy_engine = IntelligentOccupancyEngine()
        self.metrics_extractor = VehicleMetricsExtractor()
        
        # Cache space geometries
        self._space_geometry_cache: dict[str, object] = {}
    
    def analyze_frame_advanced(
        self,
        frame: np.ndarray,
        detections: list[EnhancedDetection],
        slots: list[ParkingSlot],
        frame_num: int
    ) -> dict[str, AdvancedSlotAnalysis]:
        """Comprehensive frame analysis with all intelligence"""
        
        # Build space geometry cache
        for slot in slots:
            if slot.id not in self._space_geometry_cache:
                self._space_geometry_cache[slot.id] = (
                    self.spatial_reasoner.analyze_space_geometry(slot)
                )
        
        # Extract metrics for all detections
        enhanced_detections_with_metrics = []
        for det in detections:
            metrics = self.metrics_extractor.extract_metrics(frame, det)
            enhanced_dets = EnhancedDetection(
                class_name=det.class_name,
                confidence=det.confidence,
                bbox_xyxy=det.bbox_xyxy,
                centroid=det.centroid,
                vehicle_metrics=metrics,
                track_id=det.track_id,
                observed_at=det.observed_at,
                model_version=det.model_version,
                multi_model_agree=det.multi_model_agree
            )
            enhanced_detections_with_metrics.append(enhanced_dets)
        
        # Update temporal tracking
        self.temporal_tracker.update_tracks(
            enhanced_detections_with_metrics,
            frame_num
        )
        
        # Match each detection to parking spaces
        detection_matches: dict[str, list] = {slot.id: [] for slot in slots}
        
        for det in enhanced_detections_with_metrics:
            for slot in slots:
                space_geom = self._space_geometry_cache[slot.id]
                match = self.spatial_reasoner.match_vehicle_to_space(
                    det, space_geom, frame
                )
                
                # Only keep matches with reasonable score
                if match.match_score > 0.2:
                    detection_matches[slot.id].append(match)
        
        # Generate occupancy analysis for each slot
        results: dict[str, AdvancedSlotAnalysis] = {}
        
        for slot in slots:
            matches = detection_matches[slot.id]
            
            occupancy_state, confidence = self.occupancy_engine.update_from_detections(
                slot.id,
                matches,
                frame_age_seconds=1.0
            )
            
            # Calculate composite scores
            if matches:
                best_match = max(matches, key=lambda m: m.match_score)
                match_quality = best_match.match_score
                vehicle_size_match = best_match.confidence_factors.get('area_match', 0.5)
            else:
                match_quality = 0.0
                vehicle_size_match = 0.5  # Neutral for free spaces
            
            # Temporal consistency from tracking
            temporal_consistency = self._calculate_temporal_consistency(slot.id)
            
            debug_info = {
                'num_matches': len(matches),
                'best_match_quality': match_quality if matches else None,
                'detection_confidence': max(
                    [d.confidence for d in enhanced_detections_with_metrics], default=0.0
                ),
                'temporal_age': self.temporal_tracker.active_tracks.get(
                    slot.id, {}
                ).__dict__ if hasattr(self.temporal_tracker.active_tracks.get(slot.id, {}), '__dict__') else {},
            }
            
            results[slot.id] = AdvancedSlotAnalysis(
                slot_id=slot.id,
                occupancy_state=occupancy_state,
                confidence=confidence,
                match_quality=match_quality,
                vehicle_size_match=vehicle_size_match,
                temporal_consistency=temporal_consistency,
                debug_info=debug_info
            )
        
        return results
    
    def _calculate_temporal_consistency(self, slot_id: str) -> float:
        """Calculate consistency from tracking history"""
        
        # This would integrate with temporal tracker
        # For now, return neutral value
        return 0.8
    
    def quality(self, frame: np.ndarray) -> dict:
        """Comprehensive frame quality metrics"""
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Blur detection
        blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        blur_score = min(blur_variance / 500.0, 1.0)
        
        # Brightness
        brightness = float(gray.mean()) / 255.0
        brightness_score = max(0.0, 1.0 - abs(brightness - 0.5) * 2.0)
        
        # Contrast
        contrast = float(np.std(gray)) / 128.0
        contrast_score = min(contrast, 1.0)
        
        # Overall quality
        quality_score = (blur_score + brightness_score + contrast_score) / 3.0
        
        return {
            'quality_score': quality_score,
            'blur_score': round(blur_score, 4),
            'brightness_score': round(brightness_score, 4),
            'contrast_score': round(contrast_score, 4),
        }


# Legacy compatibility
class LegacyFrameAnalyzer:
    """Backward compatible interface to advanced analyzer"""
    
    def __init__(self):
        self.advanced = AdvancedFrameAnalyzer()
    
    def quality(self, frame: np.ndarray) -> object:
        """Legacy quality method"""
        from app.vision.frame_analyzer import FrameQuality
        
        advanced_quality = self.advanced.quality(frame)
        return FrameQuality(
            blur_score=advanced_quality['blur_score'],
            brightness_score=advanced_quality['brightness_score']
        )
