from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from app.bootstrap import AppContext
from app.models import EntryExitSummary, HeatmapResponse, OccupancyPrediction


def create_analytics_router(get_context: Callable[[], AppContext]) -> APIRouter:
    router = APIRouter(prefix="/analytics", tags=["analytics"])

    @router.get("/entry-exit", response_model=EntryExitSummary)
    def entry_exit_summary(
        camera_id: str | None = None,
        context: AppContext = Depends(get_context),
    ) -> EntryExitSummary:
        return context.analytics_engine.entry_exit_summary(
            context.parking.event_snapshot(),
            camera_id=camera_id,
        )

    @router.get("/heatmap", response_model=HeatmapResponse)
    def heatmap(
        site_id: str | None = None,
        camera_id: str | None = None,
        cell_size: Annotated[float, Query(ge=1, allow_inf_nan=False)] = 80.0,
        context: AppContext = Depends(get_context),
    ) -> HeatmapResponse:
        """Count currently occupied slot centers in each camera's pixel grid."""
        if camera_id is not None and camera_id not in context.repository.cameras:
            raise HTTPException(status_code=404, detail=f"Unknown camera: {camera_id}")
        return context.analytics_engine.occupancy_heatmap(
            context.repository.slot_snapshot(site_id),
            site_id=site_id,
            camera_id=camera_id,
            cell_size=cell_size,
        )

    @router.get("/predictions/occupancy", response_model=OccupancyPrediction)
    def occupancy_prediction(
        site_id: str | None = None,
        horizon_minutes: Annotated[int, Query(ge=5, le=24 * 60)] = 60,
        context: AppContext = Depends(get_context),
    ) -> OccupancyPrediction:
        return context.analytics_engine.predict_occupancy(
            [state for _, state in context.repository.slot_snapshot(site_id)],
            site_id=site_id,
            horizon_minutes=horizon_minutes,
        )

    return router
