"""
Enhanced Vision Routes with Grid Support
Integrates intelligent detection with grid calibration
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException

from app.bootstrap import AppContext
from app.config import settings
from app.models import ParkingSlotView, OccupancyState, SlotOccupancy, TopDownLotView
from app.vision.grid_calibration import GridLayoutAnalyzer, grid_calibration_service
from app.observability.vision_traces import vision_tracer, metrics_collector

logger = logging.getLogger(__name__)


def create_enhanced_vision_router(get_context: Callable[[], AppContext]) -> APIRouter:
    """Create enhanced vision routes with grid support"""
    
    router = APIRouter(prefix="/vision", tags=["vision"])
    
    @router.get("/health")
    def get_vision_health(context: AppContext = Depends(get_context)):
        """Get vision system health"""
        
        status = context.vision_pipeline.get_system_status()
        
        return {
            'status': 'operational',
            'frames_processed': status.get('frames_processed', 0),
            'average_reliability': status.get('average_reliability', 0.0),
            'detections_total': status.get('total_detections', 0),
            'error_rate': status.get('error_rate', 0.0),
            'configuration': status.get('configuration', {}),
            'timestamp': __import__('datetime').datetime.now().isoformat()
        }
    
    @router.get("/analysis/{camera_id}")
    def get_latest_analysis(
        camera_id: str,
        context: AppContext = Depends(get_context)
    ):
        """Get latest vision analysis for camera"""
        
        try:
            summary = context.vision_integration.get_occupancy_summary()
            reliability = context.vision_integration.get_average_system_reliability()
            
            return {
                'camera_id': camera_id,
                'timestamp': __import__('datetime').datetime.now().isoformat(),
                'occupancy': summary,
                'system_reliability': reliability,
                'high_confidence_spaces': context.vision_integration.get_high_confidence_spaces(0.85),
                'uncertain_spaces': context.vision_integration.get_uncertain_spaces(0.6),
            }
        
        except Exception as e:
            logger.error(f"Error getting analysis: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @router.get("/space/{slot_id}")
    def get_space_details(
        slot_id: str,
        context: AppContext = Depends(get_context)
    ):
        """Get detailed information about a parking space"""
        
        details = context.vision_integration.get_space_details(slot_id)
        
        if not details:
            raise HTTPException(status_code=404, detail=f"Space {slot_id} not found")
        
        return details
    
    @router.post("/query")
    def execute_vision_query(
        query: dict,
        context: AppContext = Depends(get_context)
    ):
        """Execute a vision-aware query"""
        
        try:
            # Validate and sanitize query
            from app.security.vision_guardrails import VisionInputGuard
            guard = VisionInputGuard()
            query = guard.sanitize_query(query)
            
            if not context.vision_security.validate_query_parameters(query):
                raise HTTPException(status_code=400, detail="Invalid query parameters")
            
            # Execute query
            result = context.vision_query_executor.query_occupancy(query)
            
            # Audit
            context.vision_security.audit_vision_query(
                query_type=query.get('query_type', 'unknown'),
                user_id=None,
                query=query,
                result_count=len(result.get('results', []))
            )
            
            return result
        
        except Exception as e:
            logger.error(f"Query execution error: {e}")
            context.vision_security.audit_vision_error(
                query_type=query.get('query_type', 'unknown'),
                user_id=None,
                error=str(e)
            )
            raise HTTPException(status_code=500, detail=str(e))
    
    @router.get("/traces")
    def get_recent_traces(
        limit: int = 100,
        context: AppContext = Depends(get_context)
    ):
        """Get recent operation traces"""
        
        traces = vision_tracer.get_recent_traces(limit=limit)
        
        return {
            'traces': [
                {
                    'trace_id': str(t.trace_id),
                    'timestamp': t.timestamp.isoformat(),
                    'operation': t.operation_type,
                    'duration_ms': t.duration_ms,
                    'status': t.status,
                }
                for t in traces
            ],
            'count': len(traces)
        }
    
    @router.get("/metrics")
    def get_system_metrics(context: AppContext = Depends(get_context)):
        """Get system metrics"""
        
        return {
            'health': vision_tracer.get_system_health_report(),
            'metrics': metrics_collector.get_all_metrics_summary()
        }
    
    @router.post("/calibrate-grid")
    def calibrate_grid(
        columns: int = 8,
        rows: int = 15,
        sides: int = 1,
        image_width: int = 1920,
        image_height: int = 1080,
        margin_top: int = 30,
        margin_bottom: int = 30,
        margin_left: int = 30,
        margin_right: int = 30,
        gutter_horizontal: int = 5,
        gutter_vertical: int = 5,
        site_id: str = settings.default_site_id,
        zone_id: str = "main-lot",
        camera_id: str = settings.default_camera_id,
        context: AppContext = Depends(get_context),
    ):
        """Setup grid calibration for parking lot"""
        
        try:
            grid_calibration_service.setup_grid(
                image_width=image_width,
                image_height=image_height,
                columns=columns,
                rows=rows,
                sides=sides,
                margin_top=margin_top,
                margin_bottom=margin_bottom,
                margin_left=margin_left,
                margin_right=margin_right,
                gutter_horizontal=gutter_horizontal,
                gutter_vertical=gutter_vertical,
            )
            
            # Generate spaces
            spaces = grid_calibration_service.generate_spaces(
                site_id=site_id,
                zone_id=zone_id,
            )

            # Replace repository slots for this site and seed occupancy
            context.repository.slots = {
                slot_id: slot
                for slot_id, slot in context.repository.slots.items()
                if slot.site_id != site_id
            }
            context.repository.occupancy = {
                slot_id: state
                for slot_id, state in context.repository.occupancy.items()
                if slot_id in context.repository.slots
            }

            observed_at = datetime.now(timezone.utc)
            for slot in spaces.values():
                context.repository.upsert_slot(slot)
                context.repository.occupancy[slot.id] = SlotOccupancy(
                    slot_id=slot.id,
                    state=OccupancyState.unknown,
                    confidence=0.5,
                    camera_id=camera_id,
                    layout_version=slot.layout_version,
                    model_version="grid-calibration",
                    trace_id="grid-calibration",
                    observed_at=observed_at,
                )

            # Refresh cached spaces for enhanced routes
            context.parking_spaces = {slot.id: slot for slot in spaces.values()}
            
            logger.info(f"Generated grid: {len(spaces)} spaces ({columns}×{rows}×{sides})")
            
            return {
                'status': 'success',
                'spaces_generated': len(spaces),
                'configuration': {
                    'columns': columns,
                    'rows': rows,
                    'sides': sides,
                    'margins': {
                        'top': margin_top,
                        'bottom': margin_bottom,
                        'left': margin_left,
                        'right': margin_right,
                    },
                    'gutters': {
                        'horizontal': gutter_horizontal,
                        'vertical': gutter_vertical,
                    },
                    'total': len(spaces)
                },
                'spaces': list(spaces.keys())[:10],  # First 10 space IDs
                'applied_to_repository': True,
                'site_id': site_id,
                'zone_id': zone_id,
            }
        
        except Exception as e:
            logger.error(f"Grid calibration error: {e}")
            raise HTTPException(status_code=400, detail=str(e))

    @router.get("/auto-grid")
    def auto_grid(
        image_width: int | None = None,
        image_height: int | None = None,
        detected_spaces: int | None = None,
        camera_id: str = settings.default_camera_id,
        context: AppContext = Depends(get_context),
    ):
        """Propose a grid layout for uncalibrated lots."""
        camera = context.repository.cameras.get(camera_id)
        width = int(image_width or (camera.frame_width if camera and camera.frame_width else 0) or 1920)
        height = int(image_height or (camera.frame_height if camera and camera.frame_height else 0) or 1080)
        requested_spaces = detected_spaces or max(len(context.repository.slots), 120)
        config = GridLayoutAnalyzer.detect_grid_structure(
            image_width=width,
            image_height=height,
            detected_spaces=requested_spaces,
        )
        total_spaces = config.columns * config.rows * config.sides
        return {
            "status": "ok",
            "suggested": {
                "columns": config.columns,
                "rows": config.rows,
                "sides": config.sides,
                "image_width": width,
                "image_height": height,
                "margin_top": 30,
                "margin_bottom": 30,
                "margin_left": 30,
                "margin_right": 30,
                "gutter_horizontal": 5,
                "gutter_vertical": 5,
            },
            "detected_spaces": requested_spaces,
            "total_spaces": total_spaces,
            "source": "heuristic",
        }
    
    @router.get("/lot-view/{camera_id}")
    def get_lot_view(
        camera_id: str,
        context: AppContext = Depends(get_context)
    ):
        """Get top-down lot view with occupancy"""
        
        try:
            slot_views = []
            for slot_id, history in context.vision_integration.occupancy_history.items():
                state_str = history.get('state', 'unknown')
                state = OccupancyState(state_str)
                
                # Get space geometry if available
                space = context.parking_spaces.get(slot_id)
                if not space:
                    continue
                
                camera = context.repository.cameras.get(camera_id)
                site_id = camera.site_id if camera is not None else settings.default_site_id
                slot_view = ParkingSlotView(
                    slot_id=slot_id,
                    site_id=site_id,
                    zone_id=space.zone_id,
                    slot_type=space.slot_type,
                    polygon=space.polygon,
                    state=state,
                    confidence=history.get('confidence', 0.5),
                    camera_id=camera_id,
                    layout_version=space.layout_version,
                    observed_at=__import__('datetime').datetime.now()
                )
                slot_views.append(slot_view)
            
            # Return top-down view
            camera = context.repository.cameras.get(camera_id)
            return TopDownLotView(
                site_id=camera.site_id if camera is not None else settings.default_site_id,
                width=camera.frame_width if camera and camera.frame_width else 1920,
                height=camera.frame_height if camera and camera.frame_height else 1080,
                reference_image_uri=camera.reference_image_uri if camera is not None else None,
                slots=slot_views,
            ).model_dump()
        
        except Exception as e:
            logger.error(f"Lot view error: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @router.get("/evidence/{slot_id}")
    def get_occupancy_evidence(
        slot_id: str,
        limit: int = 50,
        context: AppContext = Depends(get_context)
    ):
        """Get evidence trail for occupancy decisions"""
        
        from app.observability.vision_traces import vision_evidence
        
        evidence_list = vision_evidence.get_evidence(slot_id)
        
        return {
            'slot_id': slot_id,
            'evidence_count': len(evidence_list),
            'evidence': evidence_list[-limit:],
        }
    
    return router
