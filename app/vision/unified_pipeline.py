"""
Unified Vision Pipeline Service
Orchestrates intelligent detection, analysis, and occupancy determination
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np

from app.models import ParkingSlot
from app.vision.advanced_frame_analyzer import AdvancedFrameAnalyzer, AdvancedSlotAnalysis
from app.vision.intelligent_engine import (
    EnhancedDetection,
    MultiModelEnsemble,
    VehicleMetricsExtractor,
)

logger = logging.getLogger(__name__)


@dataclass
class VisionAnalysisResult:
    """Complete analysis result for a frame"""
    frame_id: str
    camera_id: str
    frame_number: int
    timestamp: datetime
    
    # Quality metrics
    frame_quality: dict
    
    # Detection results
    detections: list[EnhancedDetection]
    detection_count: int
    multi_model_consensus: bool
    
    # Occupancy analysis
    slot_analyses: dict[str, AdvancedSlotAnalysis]
    occupied_count: int
    free_count: int
    unknown_count: int
    
    # System health
    confidence_average: float
    system_reliability: float
    
    # Audit trail
    models_used: list[str] = field(default_factory=list)
    processing_version: str = "vision-v2-intelligent"


class UnifiedVisionPipeline:
    """
    Production-grade vision pipeline combining:
    - Multi-model detection ensemble
    - Intelligent spatial reasoning
    - Vehicle size and shape analysis
    - Temporal tracking and consistency
    - Advanced occupancy determination
    """
    
    def __init__(self, max_track_age: int = 30):
        self.frame_analyzer = AdvancedFrameAnalyzer(max_track_age=max_track_age)
        self.model_ensemble = MultiModelEnsemble()
        self.metrics_extractor = VehicleMetricsExtractor()
        
        # For multi-model support, can be extended
        self.available_models = ['yolov8', 'yolov5', 'faster_rcnn']
        self.active_models = ['yolov8']  # Currently using YOLOv8, can add more
        
        # Statistics
        self.frame_count = 0
        self.total_detections = 0
    
    def process_frame(
        self,
        frame: np.ndarray,
        camera_id: str,
        slots: list[ParkingSlot],
        frame_id: str = "auto",
        detections_from_model: Optional[list[dict]] = None
    ) -> VisionAnalysisResult:
        """
        Process a single frame with full intelligence
        
        Args:
            frame: Input image
            camera_id: Camera identifier
            slots: List of parking spaces
            frame_id: Frame identifier
            detections_from_model: Optional pre-computed detections (for integration)
        
        Returns:
            Complete analysis result with occupancy, quality, and debug info
        """
        
        self.frame_count += 1
        if frame_id == "auto":
            frame_id = f"{camera_id}-{self.frame_count}"
        
        # 1. Frame quality assessment
        quality_metrics = self.frame_analyzer.quality(frame)
        
        # 2. Get detections (mock or real)
        if detections_from_model:
            # Use provided detections
            enhanced_detections = self._convert_detections(detections_from_model, frame)
        else:
            # In production, would call actual YOLOv8 here
            enhanced_detections = []
        
        self.total_detections += len(enhanced_detections)
        
        # 3. Multi-model ensemble (if multiple models available)
        # For now using single model, can be extended
        consensus_detections = enhanced_detections
        multi_model_consensus = len(self.active_models) > 1
        
        # 4. Advanced frame analysis
        slot_analyses = self.frame_analyzer.analyze_frame_advanced(
            frame,
            consensus_detections,
            slots,
            self.frame_count
        )
        
        # 5. Calculate aggregate statistics
        occupied_count = sum(
            1 for a in slot_analyses.values()
            if a.occupancy_state == 'occupied'
        )
        free_count = sum(
            1 for a in slot_analyses.values()
            if a.occupancy_state == 'free'
        )
        unknown_count = sum(
            1 for a in slot_analyses.values()
            if a.occupancy_state == 'unknown'
        )
        
        # Average confidence across all analyzed slots
        confidences = [a.confidence for a in slot_analyses.values()]
        confidence_average = np.mean(confidences) if confidences else 0.5
        
        # System reliability (based on quality and detections)
        system_reliability = self._calculate_system_reliability(
            quality_metrics,
            len(enhanced_detections),
            confidence_average
        )
        
        return VisionAnalysisResult(
            frame_id=frame_id,
            camera_id=camera_id,
            frame_number=self.frame_count,
            timestamp=datetime.now(),
            frame_quality=quality_metrics,
            detections=consensus_detections,
            detection_count=len(consensus_detections),
            multi_model_consensus=multi_model_consensus,
            slot_analyses=slot_analyses,
            occupied_count=occupied_count,
            free_count=free_count,
            unknown_count=unknown_count,
            confidence_average=confidence_average,
            system_reliability=system_reliability,
            models_used=self.active_models
        )
    
    def _convert_detections(
        self,
        detections: list[dict],
        frame: np.ndarray
    ) -> list[EnhancedDetection]:
        """Convert raw detections to EnhancedDetection with metrics"""
        
        enhanced = []
        for det in detections:
            bbox = det['bbox']
            confidence = det.get('confidence', 0.8)
            
            x1, y1, x2, y2 = bbox
            centroid = ((x1 + x2) / 2, (y1 + y2) / 2)
            
            # Extract vehicle metrics
            dummy_det = EnhancedDetection(
                class_name='vehicle',
                confidence=confidence,
                bbox_xyxy=bbox,
                centroid=centroid,
                vehicle_metrics=None
            )
            metrics = self.metrics_extractor.extract_metrics(frame, dummy_det)
            
            enhanced_det = EnhancedDetection(
                class_name='vehicle',
                confidence=confidence,
                bbox_xyxy=bbox,
                centroid=centroid,
                vehicle_metrics=metrics,
                multi_model_agree=False
            )
            enhanced.append(enhanced_det)
        
        return enhanced
    
    def _calculate_system_reliability(
        self,
        quality_metrics: dict,
        detection_count: int,
        confidence_average: float
    ) -> float:
        """Calculate overall system reliability score"""
        
        # Quality component
        quality_score = quality_metrics.get('quality_score', 0.5)
        
        # Detection component (penalty if too few or too many)
        # Typical parking lot has 10-100 vehicles visible
        if detection_count == 0:
            detection_score = 0.5  # No detections, camera might be occluded
        elif detection_count < 3:
            detection_score = 0.7
        elif detection_count < 50:
            detection_score = 1.0
        else:
            detection_score = max(0.5, 1.0 - (detection_count - 50) / 100)
        
        # Confidence component
        confidence_score = min(confidence_average, 1.0)
        
        # Weighted average
        reliability = (
            quality_score * 0.3 +
            detection_score * 0.3 +
            confidence_score * 0.4
        )
        
        return min(max(reliability, 0.0), 1.0)
    
    def get_occupancy_summary(self, result: VisionAnalysisResult) -> dict:
        """Extract occupancy summary from analysis result"""
        
        total = len(result.slot_analyses)
        
        return {
            'timestamp': result.timestamp.isoformat(),
            'total_slots': total,
            'occupied': result.occupied_count,
            'free': result.free_count,
            'unknown': result.unknown_count,
            'occupancy_rate': result.occupied_count / max(total, 1),
            'availability_rate': result.free_count / max(total, 1),
            'system_reliability': result.system_reliability,
            'average_confidence': result.confidence_average,
            'detections_made': result.detection_count,
            'multi_model_consensus': result.multi_model_consensus,
        }
    
    def get_detailed_analysis(self, result: VisionAnalysisResult) -> dict:
        """Get detailed analysis with per-space information"""
        
        detailed_slots = {}
        for slot_id, analysis in result.slot_analyses.items():
            detailed_slots[slot_id] = {
                'state': analysis.occupancy_state,
                'confidence': analysis.confidence,
                'match_quality': analysis.match_quality,
                'vehicle_size_match': analysis.vehicle_size_match,
                'temporal_consistency': analysis.temporal_consistency,
                'debug': analysis.debug_info
            }
        
        return {
            'summary': self.get_occupancy_summary(result),
            'slots': detailed_slots,
            'frame_quality': result.frame_quality,
            'system_health': {
                'reliability': result.system_reliability,
                'models_used': result.models_used,
                'version': result.processing_version,
            }
        }


# Backward compatibility layer
class LegacyVisionPipelineAdapter:
    """Adapts new intelligent pipeline to existing system interfaces"""
    
    def __init__(self):
        self.pipeline = UnifiedVisionPipeline()
    
    def analyze_video_frame(
        self,
        frame: np.ndarray,
        camera_id: str,
        slots: list[ParkingSlot],
        detections: Optional[list[dict]] = None
    ) -> dict:
        """Legacy interface for video frame analysis"""
        
        result = self.pipeline.process_frame(
            frame,
            camera_id,
            slots,
            detections_from_model=detections
        )
        
        # Convert to legacy format
        slot_scores = []
        for slot in slots:
            analysis = result.slot_analyses.get(slot.id)
            if analysis:
                slot_scores.append({
                    'slot_id': slot.id,
                    'occupancy_score': (
                        0.9 if analysis.occupancy_state == 'occupied'
                        else 0.1
                    ),
                    'confidence': analysis.confidence,
                    'quality_score': result.frame_quality['quality_score']
                })
        
        return {
            'status': 'success',
            'frame_quality': result.frame_quality,
            'detections': len(result.detections),
            'slot_scores': slot_scores,
            'system_reliability': result.system_reliability
        }
