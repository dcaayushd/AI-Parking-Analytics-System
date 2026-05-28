"""
Vision System Integration Service
Bridges intelligent vision pipeline with business logic, analytics, and RAG
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

from app.vision.unified_pipeline import VisionAnalysisResult

logger = logging.getLogger(__name__)


@dataclass
class OccupancyChange:
    """Represents a parking space occupancy state change"""
    slot_id: str
    camera_id: str
    old_state: str
    new_state: str
    confidence: float
    match_quality: float
    vehicle_size_match: float
    frame_quality: dict
    model_version: str
    timestamp: datetime
    evidence_trail: dict


class VisionIntegrationService:
    """Integrates vision pipeline with business services"""
    
    def __init__(self):
        self.occupancy_history: dict[str, dict] = {}  # slot_id -> last state/confidence
        self.recent_changes: list[OccupancyChange] = []
        self.system_reliability_history: list[float] = []
    
    def process_vision_result(
        self,
        result: VisionAnalysisResult
    ) -> list[OccupancyChange]:
        """Process vision pipeline result and generate business events"""
        
        changes = []
        
        for slot_id, analysis in result.slot_analyses.items():
            old_data = self.occupancy_history.get(slot_id, {})
            old_state = old_data.get('state', 'unknown')
            
            # Check if state changed
            if analysis.occupancy_state != old_state:
                change = OccupancyChange(
                    slot_id=slot_id,
                    camera_id=result.camera_id,
                    old_state=old_state,
                    new_state=analysis.occupancy_state,
                    confidence=analysis.confidence,
                    match_quality=analysis.match_quality,
                    vehicle_size_match=analysis.vehicle_size_match,
                    frame_quality=result.frame_quality,
                    model_version=result.processing_version,
                    timestamp=result.timestamp,
                    evidence_trail={
                        'spatial_match': analysis.confidence_factors if hasattr(analysis, 'confidence_factors') else {},
                        'temporal_consistency': analysis.temporal_consistency,
                        'debug_info': analysis.debug_info
                    }
                )
                changes.append(change)
            
            # Update history
            self.occupancy_history[slot_id] = {
                'state': analysis.occupancy_state,
                'confidence': analysis.confidence,
                'timestamp': result.timestamp,
                'match_quality': analysis.match_quality
            }
        
        # Track system reliability
        self.system_reliability_history.append(result.system_reliability)
        if len(self.system_reliability_history) > 1000:
            self.system_reliability_history.pop(0)
        
        self.recent_changes.extend(changes)
        if len(self.recent_changes) > 100:
            self.recent_changes = self.recent_changes[-100:]
        
        return changes
    
    def get_occupancy_summary(self) -> dict:
        """Get current occupancy summary"""
        
        occupied = sum(
            1 for h in self.occupancy_history.values()
            if h.get('state') == 'occupied'
        )
        free = sum(
            1 for h in self.occupancy_history.values()
            if h.get('state') == 'free'
        )
        unknown = sum(
            1 for h in self.occupancy_history.values()
            if h.get('state') == 'unknown'
        )
        
        total = occupied + free + unknown
        
        avg_confidence = (
            sum(h.get('confidence', 0.5) for h in self.occupancy_history.values()) /
            max(total, 1)
        )
        
        return {
            'total_spaces': total,
            'occupied': occupied,
            'free': free,
            'unknown': unknown,
            'occupancy_rate': occupied / max(total, 1),
            'availability_rate': free / max(total, 1),
            'average_confidence': avg_confidence,
            'system_reliability': self.get_average_system_reliability()
        }
    
    def get_average_system_reliability(self) -> float:
        """Get average system reliability over recent frames"""
        
        if not self.system_reliability_history:
            return 0.5
        
        # Return average of last 30 frames
        recent = self.system_reliability_history[-30:]
        return sum(recent) / len(recent)
    
    def get_space_details(self, slot_id: str) -> dict | None:
        """Get detailed information about a specific space"""
        
        history = self.occupancy_history.get(slot_id)
        if not history:
            return None
        
        # Find recent changes for this space
        recent_changes = [
            c for c in self.recent_changes
            if c.slot_id == slot_id
        ][-5:]  # Last 5 changes
        
        return {
            'slot_id': slot_id,
            'current_state': history.get('state', 'unknown'),
            'confidence': history.get('confidence', 0.0),
            'last_updated': history.get('timestamp'),
            'match_quality': history.get('match_quality', 0.0),
            'recent_changes': [
                {
                    'timestamp': c.timestamp.isoformat(),
                    'from_state': c.old_state,
                    'to_state': c.new_state,
                    'confidence': c.confidence
                }
                for c in recent_changes
            ]
        }
    
    def get_high_confidence_spaces(
        self,
        threshold: float = 0.85
    ) -> list[str]:
        """Get spaces with high confidence occupancy determination"""
        
        return [
            slot_id for slot_id, history in self.occupancy_history.items()
            if history.get('confidence', 0) >= threshold
        ]
    
    def get_uncertain_spaces(
        self,
        threshold: float = 0.6
    ) -> list[str]:
        """Get spaces with uncertain occupancy"""
        
        return [
            slot_id for slot_id, history in self.occupancy_history.items()
            if history.get('confidence', 0) < threshold
        ]
    
    def generate_rag_context(self) -> dict:
        """Generate context for RAG system"""
        
        return {
            'occupancy_summary': self.get_occupancy_summary(),
            'high_confidence_spaces': self.get_high_confidence_spaces(),
            'uncertain_spaces': self.get_uncertain_spaces(),
            'recent_changes_count': len(self.recent_changes),
            'system_reliability': self.get_average_system_reliability(),
            'timestamp': datetime.now().isoformat()
        }


class AnalyticsIntegrationService:
    """Integrates vision data with analytics pipeline"""
    
    def __init__(self):
        self.dwell_times: dict[str, dict] = {}  # slot_id -> {vehicle_id, enter_time, exit_time}
        self.heatmap_data: dict[str, list] = {}  # slot_id -> [timestamps]
    
    def record_occupancy_change(self, change: OccupancyChange) -> None:
        """Record occupancy change for analytics"""
        
        if change.new_state == 'occupied':
            # Vehicle entered
            if change.slot_id not in self.dwell_times:
                self.dwell_times[change.slot_id] = {
                    'enter_time': change.timestamp,
                    'confidence': change.confidence
                }
        
        elif change.new_state == 'free' and change.slot_id in self.dwell_times:
            # Vehicle exited
            entry = self.dwell_times[change.slot_id]
            dwell_seconds = (change.timestamp - entry['enter_time']).total_seconds()
            
            # Record dwell time
            logger.info(f"Dwell time {change.slot_id}: {dwell_seconds} seconds")
            
            del self.dwell_times[change.slot_id]
        
        # Record for heatmap
        if change.slot_id not in self.heatmap_data:
            self.heatmap_data[change.slot_id] = []
        
        self.heatmap_data[change.slot_id].append(change.timestamp)
    
    def get_dwell_statistics(self) -> dict:
        """Get dwell time statistics"""
        
        # This would connect to actual analytics warehouse
        return {
            'average_dwell_time': 600,  # seconds (placeholder)
            'median_dwell_time': 420,
            'p95_dwell_time': 1800
        }


class QueryExecutionService:
    """Executes vision-aware queries"""
    
    def __init__(self, integration_service: VisionIntegrationService):
        self.integration = integration_service
    
    def query_occupancy(self, query: dict) -> dict:
        """Execute occupancy query"""
        
        # Example: "spaces with occupancy > 80% and confidence > 0.8"
        occupancy_summary = self.integration.get_occupancy_summary()
        
        result = {
            'query_type': 'occupancy',
            'results': occupancy_summary
        }
        
        if query.get('filter_by_confidence'):
            high_confidence = self.integration.get_high_confidence_spaces(
                query['filter_by_confidence']
            )
            result['high_confidence_spaces'] = high_confidence
        
        return result
    
    def query_recent_changes(self, query: dict) -> dict:
        """Query recent occupancy changes"""
        
        minutes = query.get('minutes', 60)
        
        recent = [
            c for c in self.integration.recent_changes
            if (datetime.now() - c.timestamp).total_seconds() < minutes * 60
        ]
        
        return {
            'query_type': 'recent_changes',
            'time_window_minutes': minutes,
            'changes': [
                {
                    'slot_id': c.slot_id,
                    'from': c.old_state,
                    'to': c.new_state,
                    'timestamp': c.timestamp.isoformat(),
                    'confidence': c.confidence
                }
                for c in recent
            ]
        }
    
    def query_unreliable_spaces(self, query: dict) -> dict:
        """Query spaces with low detection confidence"""
        
        threshold = query.get('confidence_threshold', 0.6)
        uncertain = self.integration.get_uncertain_spaces(threshold)
        
        details = [
            self.integration.get_space_details(slot_id)
            for slot_id in uncertain
        ]
        
        return {
            'query_type': 'unreliable_spaces',
            'confidence_threshold': threshold,
            'spaces': details
        }
