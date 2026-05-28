"""
Vision System Configuration and Orchestration
Central configuration for all vision processing components
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.vision.unified_pipeline import UnifiedVisionPipeline


@dataclass
class VisionSystemConfig:
    """Comprehensive vision system configuration"""
    
    # Detection configuration
    detection_model: str = "yolov8"  # Can expand to support multiple
    confidence_threshold: float = 0.45  # Lower threshold, improved by ensemble
    multi_model_enabled: bool = False  # Can enable for additional robustness
    
    # Occupancy thresholds
    occupancy_enter_threshold: float = 0.65  # Match/coverage needed for occupied
    occupancy_exit_threshold: float = 0.35   # Match/coverage needed to transition free
    confidence_decay: float = 0.95  # Temporal decay for old observations
    
    # Spatial reasoning
    enable_spatial_reasoning: bool = True
    enable_vehicle_size_validation: bool = True
    enable_position_validation: bool = True
    
    # Tracking configuration
    max_track_age: int = 30  # Max frames to keep track
    temporal_smoothing: bool = True
    
    # Frame quality requirements
    min_blur_score: float = 0.3
    min_brightness_score: float = 0.3
    min_contrast_score: float = 0.2
    
    # Output configuration
    include_debug_info: bool = True
    include_confidence_factors: bool = True
    
    # Processing mode
    processing_mode: Literal["realtime", "batch", "streaming"] = "realtime"
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary"""
        return {
            'detection_model': self.detection_model,
            'confidence_threshold': self.confidence_threshold,
            'multi_model_enabled': self.multi_model_enabled,
            'occupancy_enter_threshold': self.occupancy_enter_threshold,
            'occupancy_exit_threshold': self.occupancy_exit_threshold,
            'confidence_decay': self.confidence_decay,
            'enable_spatial_reasoning': self.enable_spatial_reasoning,
            'enable_vehicle_size_validation': self.enable_vehicle_size_validation,
            'enable_position_validation': self.enable_position_validation,
            'max_track_age': self.max_track_age,
            'temporal_smoothing': self.temporal_smoothing,
            'min_blur_score': self.min_blur_score,
            'min_brightness_score': self.min_brightness_score,
            'min_contrast_score': self.min_contrast_score,
            'include_debug_info': self.include_debug_info,
            'include_confidence_factors': self.include_confidence_factors,
            'processing_mode': self.processing_mode,
        }


class VisionSystemOrchestrator:
    """Orchestrates the entire vision processing system"""
    
    def __init__(self, config: VisionSystemConfig | None = None):
        self.config = config or VisionSystemConfig()
        self.pipeline = UnifiedVisionPipeline(
            max_track_age=self.config.max_track_age
        )
        self.statistics = {
            'frames_processed': 0,
            'total_detections': 0,
            'errors': 0,
            'average_reliability': 0.0,
        }
    
    def process_frame(
        self,
        frame,
        camera_id: str,
        slots: list,
        frame_id: str = "auto"
    ):
        """Process a single frame with current configuration"""
        
        try:
            result = self.pipeline.process_frame(
                frame,
                camera_id,
                slots,
                frame_id=frame_id,
                detections_from_model=None  # Would come from actual detector
            )
            
            # Update statistics
            self.statistics['frames_processed'] += 1
            self.statistics['total_detections'] += result.detection_count
            
            # Update running average reliability
            prev_avg = self.statistics['average_reliability']
            n = self.statistics['frames_processed']
            new_avg = (prev_avg * (n - 1) + result.system_reliability) / n
            self.statistics['average_reliability'] = new_avg
            
            return result
        
        except Exception:
            self.statistics['errors'] += 1
            raise
    
    def get_system_status(self) -> dict:
        """Get current system status"""
        
        total = self.statistics['frames_processed']
        
        return {
            'status': 'operational',
            'frames_processed': total,
            'total_detections': self.statistics['total_detections'],
            'errors': self.statistics['errors'],
            'average_reliability': self.statistics['average_reliability'],
            'average_detections_per_frame': (
                self.statistics['total_detections'] / max(total, 1)
            ),
            'error_rate': self.statistics['errors'] / max(total, 1),
            'configuration': self.config.to_dict(),
        }


# Global instances
default_config = VisionSystemConfig()
default_orchestrator = VisionSystemOrchestrator(default_config)
