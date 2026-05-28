"""
Vision System Observability & Tracing
Comprehensive logging, tracing, and evidence collection for auditing
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class VisionTrace:
    """Trace of a vision operation"""
    trace_id: str
    timestamp: datetime
    operation_type: str
    camera_id: str
    frame_number: int
    duration_ms: float
    status: str  # 'success' | 'error' | 'partial'
    metrics: dict
    error: Optional[str] = None


@dataclass
class DetectionTrace:
    """Trace of a detection event"""
    trace_id: str
    detection_id: str
    timestamp: datetime
    camera_id: str
    frame_number: int
    bbox: tuple
    confidence: float
    model_used: str
    model_version: str
    metrics: dict
    status: str


@dataclass
class OccupancyTrace:
    """Trace of an occupancy determination"""
    trace_id: str
    occupancy_id: str
    timestamp: datetime
    slot_id: str
    camera_id: str
    old_state: str
    new_state: str
    confidence: float
    match_score: float
    evidence: dict
    status: str


class VisionTracer:
    """Manages tracing and observability for vision system"""
    
    def __init__(self, max_traces: int = 10000):
        self.traces: list[VisionTrace] = []
        self.detection_traces: list[DetectionTrace] = []
        self.occupancy_traces: list[OccupancyTrace] = []
        self.max_traces = max_traces
        self.session_id = str(uuid.uuid4())
    
    def start_operation(
        self,
        operation_type: str,
        camera_id: str,
        frame_number: int
    ) -> str:
        """Start tracing an operation"""
        
        trace_id = str(uuid.uuid4())
        logger.debug(f"Started operation {operation_type} trace_id={trace_id}")
        
        return trace_id
    
    def end_operation(
        self,
        trace_id: str,
        duration_ms: float,
        metrics: dict,
        status: str = 'success',
        error: Optional[str] = None
    ) -> None:
        """Complete tracing an operation"""
        
        trace = VisionTrace(
            trace_id=trace_id,
            timestamp=datetime.now(),
            operation_type='frame_processing',
            camera_id='',
            frame_number=0,
            duration_ms=duration_ms,
            status=status,
            metrics=metrics,
            error=error
        )
        
        self.traces.append(trace)
        if len(self.traces) > self.max_traces:
            self.traces.pop(0)
        
        if status == 'error':
            logger.error(f"Operation {trace_id} failed: {error}")
        elif duration_ms > 100:
            logger.warning(f"Operation {trace_id} slow: {duration_ms}ms")
    
    def trace_detection(
        self,
        camera_id: str,
        frame_number: int,
        bbox: tuple,
        confidence: float,
        model_used: str,
        model_version: str,
        metrics: dict
    ) -> str:
        """Trace a detection event"""
        
        detection_id = str(uuid.uuid4())
        trace_id = str(uuid.uuid4())
        
        trace = DetectionTrace(
            trace_id=trace_id,
            detection_id=detection_id,
            timestamp=datetime.now(),
            camera_id=camera_id,
            frame_number=frame_number,
            bbox=bbox,
            confidence=confidence,
            model_used=model_used,
            model_version=model_version,
            metrics=metrics,
            status='success'
        )
        
        self.detection_traces.append(trace)
        if len(self.detection_traces) > self.max_traces:
            self.detection_traces.pop(0)
        
        logger.debug(
            f"Detection traced: {detection_id} conf={confidence:.2f} "
            f"model={model_used} frame={frame_number}"
        )
        
        return trace_id
    
    def trace_occupancy_change(
        self,
        slot_id: str,
        camera_id: str,
        old_state: str,
        new_state: str,
        confidence: float,
        match_score: float,
        evidence: dict
    ) -> str:
        """Trace an occupancy state change"""
        
        occupancy_id = str(uuid.uuid4())
        trace_id = str(uuid.uuid4())
        
        trace = OccupancyTrace(
            trace_id=trace_id,
            occupancy_id=occupancy_id,
            timestamp=datetime.now(),
            slot_id=slot_id,
            camera_id=camera_id,
            old_state=old_state,
            new_state=new_state,
            confidence=confidence,
            match_score=match_score,
            evidence=evidence,
            status='success'
        )
        
        self.occupancy_traces.append(trace)
        if len(self.occupancy_traces) > self.max_traces:
            self.occupancy_traces.pop(0)
        
        logger.info(
            f"Occupancy change: {slot_id} {old_state}→{new_state} "
            f"conf={confidence:.2f} match={match_score:.2f}"
        )
        
        return trace_id
    
    def get_trace(self, trace_id: str) -> Optional[VisionTrace]:
        """Retrieve a specific trace"""
        
        for trace in self.traces:
            if trace.trace_id == trace_id:
                return trace
        
        for trace in self.detection_traces:
            if trace.trace_id == trace_id:
                return trace
        
        for trace in self.occupancy_traces:
            if trace.trace_id == trace_id:
                return trace
        
        return None
    
    def get_recent_traces(self, limit: int = 100) -> list:
        """Get recent traces"""
        
        all_traces = self.traces + self.detection_traces + self.occupancy_traces
        all_traces.sort(key=lambda t: t.timestamp, reverse=True)
        
        return all_traces[:limit]
    
    def get_camera_statistics(self, camera_id: str) -> dict:
        """Get statistics for a camera"""
        
        camera_traces = [t for t in self.traces if t.camera_id == camera_id]
        
        if not camera_traces:
            return {'camera_id': camera_id, 'traces': 0}
        
        durations = [t.duration_ms for t in camera_traces]
        
        return {
            'camera_id': camera_id,
            'traces': len(camera_traces),
            'avg_duration_ms': sum(durations) / len(durations),
            'min_duration_ms': min(durations),
            'max_duration_ms': max(durations),
            'success_rate': sum(1 for t in camera_traces if t.status == 'success') / len(camera_traces),
            'error_rate': sum(1 for t in camera_traces if t.status == 'error') / len(camera_traces),
        }
    
    def export_evidence_trail(
        self,
        slot_id: str,
        camera_id: str,
        limit: int = 100
    ) -> list[dict]:
        """Export evidence trail for a slot"""
        
        relevant_traces = [
            asdict(t) for t in self.occupancy_traces
            if t.slot_id == slot_id and t.camera_id == camera_id
        ]
        
        return sorted(
            relevant_traces,
            key=lambda t: t['timestamp'],
            reverse=True
        )[:limit]
    
    def get_system_health_report(self) -> dict:
        """Generate system health report"""
        
        total_traces = len(self.traces)
        if total_traces == 0:
            return {'status': 'no_data'}
        
        successful = sum(1 for t in self.traces if t.status == 'success')
        errors = sum(1 for t in self.traces if t.status == 'error')
        partial = sum(1 for t in self.traces if t.status == 'partial')
        
        durations = [t.duration_ms for t in self.traces]
        
        return {
            'session_id': self.session_id,
            'total_operations': total_traces,
            'successful': successful,
            'errors': errors,
            'partial': partial,
            'success_rate': successful / total_traces,
            'avg_duration_ms': sum(durations) / total_traces,
            'max_duration_ms': max(durations),
            'total_detections': len(self.detection_traces),
            'total_occupancy_changes': len(self.occupancy_traces),
            'timestamp': datetime.now().isoformat()
        }


class VisionEvidence:
    """Accumulates evidence for vision decisions"""
    
    def __init__(self):
        self.evidence_store: dict[str, list[dict]] = {}  # occupancy_id -> evidence
    
    def add_evidence(
        self,
        occupancy_id: str,
        evidence_type: str,
        data: dict,
        confidence: float
    ) -> None:
        """Add evidence supporting a decision"""
        
        if occupancy_id not in self.evidence_store:
            self.evidence_store[occupancy_id] = []
        
        self.evidence_store[occupancy_id].append({
            'timestamp': datetime.now().isoformat(),
            'type': evidence_type,
            'data': data,
            'confidence': confidence
        })
    
    def get_evidence(self, occupancy_id: str) -> list[dict]:
        """Retrieve evidence for a decision"""
        
        return self.evidence_store.get(occupancy_id, [])
    
    def clear_old_evidence(self, max_age_hours: int = 24) -> None:
        """Clear evidence older than max age"""
        
        cutoff = datetime.now().timestamp() - (max_age_hours * 3600)
        
        for occupancy_id in list(self.evidence_store.keys()):
            self.evidence_store[occupancy_id] = [
                e for e in self.evidence_store[occupancy_id]
                if datetime.fromisoformat(e['timestamp']).timestamp() > cutoff
            ]
            
            if not self.evidence_store[occupancy_id]:
                del self.evidence_store[occupancy_id]


class MetricsCollector:
    """Collects system metrics"""
    
    def __init__(self):
        self.metrics: dict[str, list[float]] = {
            'frame_processing_time': [],
            'detection_count_per_frame': [],
            'occupancy_confidence': [],
            'system_reliability': [],
        }
    
    def record_metric(self, metric_name: str, value: float) -> None:
        """Record a metric"""
        
        if metric_name not in self.metrics:
            self.metrics[metric_name] = []
        
        self.metrics[metric_name].append(value)
        
        # Keep last 1000 samples
        if len(self.metrics[metric_name]) > 1000:
            self.metrics[metric_name].pop(0)
    
    def get_metric_stats(self, metric_name: str) -> dict:
        """Get statistics for a metric"""
        
        values = self.metrics.get(metric_name, [])
        if not values:
            return {}
        
        import statistics
        
        return {
            'count': len(values),
            'mean': statistics.mean(values),
            'median': statistics.median(values),
            'stdev': statistics.stdev(values) if len(values) > 1 else 0,
            'min': min(values),
            'max': max(values),
        }
    
    def get_all_metrics_summary(self) -> dict:
        """Get summary of all metrics"""
        
        return {
            name: self.get_metric_stats(name)
            for name in self.metrics
        }


# Global instances
vision_tracer = VisionTracer()
vision_evidence = VisionEvidence()
metrics_collector = MetricsCollector()
