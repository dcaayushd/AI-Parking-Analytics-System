from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Depends, Query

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
            context.parking.list_events(limit=500),
            camera_id=camera_id,
        )

    @router.get("/heatmap", response_model=HeatmapResponse)
    def heatmap(
        site_id: str | None = None,
        context: AppContext = Depends(get_context),
    ) -> HeatmapResponse:
        return context.analytics_engine.heatmap([], site_id=site_id)

    @router.get("/predictions/occupancy", response_model=OccupancyPrediction)
    def occupancy_prediction(
        site_id: str | None = None,
        horizon_minutes: Annotated[int, Query(ge=5, le=24 * 60)] = 60,
        context: AppContext = Depends(get_context),
    ) -> OccupancyPrediction:
        return context.analytics_engine.predict_occupancy(
            context.parking.list_states(site_id=site_id),
            site_id=site_id,
            horizon_minutes=horizon_minutes,
        )

    return router
