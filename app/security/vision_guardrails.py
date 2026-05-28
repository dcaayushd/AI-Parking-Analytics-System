"""
Vision System Security Guardrails
Input validation, access control, and output redaction
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)


class VisionSecurityGuardrails:
    """Security controls for vision system queries and operations"""
    
    def __init__(self):
        self.audit_log = []
        self.invalid_patterns = []
    
    def validate_space_id(self, space_id: str) -> bool:
        """Validate parking space ID format"""
        
        # Allow alphanumeric and common delimiters
        if not re.match(r'^[A-Za-z0-9\-_.]{1,50}$', space_id):
            logger.warning(f"Invalid space ID format: {space_id}")
            return False
        
        return True
    
    def validate_camera_id(self, camera_id: str) -> bool:
        """Validate camera ID format"""
        
        if not re.match(r'^[A-Za-z0-9\-_.]{1,50}$', camera_id):
            logger.warning(f"Invalid camera ID format: {camera_id}")
            return False
        
        return True
    
    def validate_time_range(
        self,
        start_time: str | None = None,
        end_time: str | None = None
    ) -> bool:
        """Validate time range format and bounds"""
        
        # Check format (ISO 8601)
        iso_pattern = r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z?$'
        
        if start_time and not re.match(iso_pattern, start_time):
            logger.warning(f"Invalid start time format: {start_time}")
            return False
        
        if end_time and not re.match(iso_pattern, end_time):
            logger.warning(f"Invalid end time format: {end_time}")
            return False
        
        # Check reasonable bounds (not requesting years of data)
        # This would be enforced at application level
        
        return True
    
    def validate_confidence_threshold(self, threshold: float) -> bool:
        """Validate confidence threshold is in valid range"""
        
        if not isinstance(threshold, (int, float)):
            return False
        
        if not 0.0 <= threshold <= 1.0:
            logger.warning(f"Invalid confidence threshold: {threshold}")
            return False
        
        return True
    
    def validate_query_parameters(self, query: dict) -> bool:
        """Comprehensive query parameter validation"""
        
        required_params = ['query_type']
        
        for param in required_params:
            if param not in query:
                logger.warning(f"Missing required parameter: {param}")
                return False
        
        query_type = query['query_type']
        
        if query_type == 'occupancy':
            if 'confidence_threshold' in query:
                if not self.validate_confidence_threshold(query['confidence_threshold']):
                    return False
        
        elif query_type == 'space_history':
            if not self.validate_space_id(query.get('space_id', '')):
                return False
            if not self.validate_time_range(
                query.get('start_time'),
                query.get('end_time')
            ):
                return False
        
        elif query_type == 'camera_diagnostics':
            if not self.validate_camera_id(query.get('camera_id', '')):
                return False
        
        return True
    
    def redact_sensitive_detection_data(self, detection: dict) -> dict:
        """Redact sensitive information from detection data"""
        
        # Remove or anonymize sensitive fields
        safe_detection = {
            'slot_id': detection.get('slot_id'),
            'state': detection.get('state'),
            'confidence': detection.get('confidence'),
            'timestamp': detection.get('timestamp'),
        }
        
        # Keep quality metrics but remove raw pixel data
        if 'quality_metrics' in detection:
            safe_detection['quality_metrics'] = {
                'blur': detection['quality_metrics'].get('blur'),
                'brightness': detection['quality_metrics'].get('brightness'),
            }
        
        return safe_detection
    
    def redact_sensitive_metrics(self, metrics: dict) -> dict:
        """Redact sensitive vehicle metrics"""
        
        # Keep only aggregate statistics, not individual vehicle signatures
        return {
            'detection_count': metrics.get('detection_count'),
            'average_confidence': metrics.get('average_confidence'),
            'occupancy_rate': metrics.get('occupancy_rate'),
        }
    
    def audit_vision_query(
        self,
        query_type: str,
        user_id: str | None,
        query: dict,
        result_count: int
    ) -> None:
        """Log vision system queries for audit trail"""
        
        audit_entry = {
            'timestamp': str(__import__('datetime').datetime.now()),
            'query_type': query_type,
            'user_id': user_id,
            'query': self._redact_query_for_logging(query),
            'result_count': result_count,
            'status': 'success'
        }
        
        self.audit_log.append(audit_entry)
        logger.info(f"Audit: {audit_entry}")
    
    def audit_vision_error(
        self,
        query_type: str,
        user_id: str | None,
        error: str
    ) -> None:
        """Log vision system errors"""
        
        audit_entry = {
            'timestamp': str(__import__('datetime').datetime.now()),
            'query_type': query_type,
            'user_id': user_id,
            'error': error,
            'status': 'error'
        }
        
        self.audit_log.append(audit_entry)
        logger.warning(f"Audit Error: {audit_entry}")
    
    def _redact_query_for_logging(self, query: dict) -> dict:
        """Redact sensitive information from query before logging"""
        
        safe_query = {}
        for key, value in query.items():
            if key in ['query_type', 'time_range', 'camera_id']:
                safe_query[key] = value
            elif key.startswith('_'):
                continue  # Skip private fields
        
        return safe_query
    
    def get_audit_log(self, limit: int = 100) -> list:
        """Get recent audit log entries"""
        
        return self.audit_log[-limit:]
    
    def check_rate_limit(
        self,
        user_id: str,
        queries_per_minute: int = 60
    ) -> bool:
        """Simple rate limiting check"""
        
        # Would be implemented with Redis/cache in production
        # For now, always return True
        return True
    
    def validate_output_safety(self, output: dict) -> bool:
        """Validate output doesn't contain sensitive data"""
        
        # Check for raw pixel data
        if 'pixel_data' in str(output):
            logger.warning("Output contains pixel data")
            return False
        
        # Check for vehicle identification data
        if 'license_plate' in str(output):
            logger.warning("Output contains license plate data")
            return False
        
        return True


class VisionInputGuard:
    """Prevents malformed input from reaching vision system"""
    
    def __init__(self):
        self.guardrails = VisionSecurityGuardrails()
    
    def validate_detection_input(self, detection: dict) -> bool:
        """Validate detection data structure"""
        
        required = ['bbox', 'confidence', 'class_name']
        
        for field in required:
            if field not in detection:
                logger.warning(f"Missing required field: {field}")
                return False
        
        # Validate bbox format
        bbox = detection.get('bbox')
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            logger.warning(f"Invalid bbox format: {bbox}")
            return False
        
        # Validate confidence
        conf = detection.get('confidence')
        if not isinstance(conf, (int, float)) or not 0.0 <= conf <= 1.0:
            logger.warning(f"Invalid confidence: {conf}")
            return False
        
        return True
    
    def validate_frame_input(self, frame: Any) -> bool:
        """Validate frame input"""
        
        import numpy as np
        
        if not isinstance(frame, np.ndarray):
            logger.warning("Frame is not numpy array")
            return False
        
        if frame.dtype not in [np.uint8, np.float32, np.float64]:
            logger.warning(f"Invalid frame dtype: {frame.dtype}")
            return False
        
        if len(frame.shape) not in [2, 3]:
            logger.warning(f"Invalid frame shape: {frame.shape}")
            return False
        
        # Check reasonable size
        if frame.shape[0] < 100 or frame.shape[0] > 10000:
            logger.warning(f"Frame height out of range: {frame.shape[0]}")
            return False
        
        if frame.shape[1] < 100 or frame.shape[1] > 10000:
            logger.warning(f"Frame width out of range: {frame.shape[1]}")
            return False
        
        return True
    
    def sanitize_query(self, query: dict) -> dict:
        """Sanitize and normalize query"""
        
        sanitized = {}
        
        for key, value in query.items():
            # Only allow whitelisted keys
            if key in ['query_type', 'space_id', 'camera_id', 'confidence_threshold',
                      'start_time', 'end_time', 'limit', 'offset']:
                sanitized[key] = value
        
        return sanitized


class VisionOutputFilter:
    """Filters and formats vision output appropriately"""
    
    def __init__(self):
        self.guardrails = VisionSecurityGuardrails()
    
    def filter_for_public_api(self, result: dict) -> dict:
        """Filter vision result for public API output"""
        
        return {
            'timestamp': result.get('timestamp'),
            'occupancy': result.get('occupancy'),
            'reliability': result.get('system_reliability'),
            'summary': {
                'occupied': result.get('occupied_count'),
                'free': result.get('free_count'),
                'unknown': result.get('unknown_count'),
                'total': result.get('total_slots'),
            }
        }
    
    def filter_for_admin_api(self, result: dict) -> dict:
        """Filter vision result for admin API output"""
        
        # Include more details but redact sensitive fields
        return {
            'timestamp': result.get('timestamp'),
            'occupancy': result.get('occupancy'),
            'reliability': result.get('system_reliability'),
            'detections': result.get('detection_count'),
            'frame_quality': result.get('frame_quality'),
            'summary': {
                'occupied': result.get('occupied_count'),
                'free': result.get('free_count'),
                'unknown': result.get('unknown_count'),
            }
        }
    
    def filter_for_debug(self, result: dict) -> dict:
        """Full debug output with all available information"""
        
        # Include everything for debugging purposes
        return result
