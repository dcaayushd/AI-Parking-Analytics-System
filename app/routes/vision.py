from __future__ import annotations

from collections.abc import Callable

from fastapi import APIRouter, Depends

from app.bootstrap import AppContext
from app.config import settings
from app.models import IllegalParkingEvent, ModelProfile, OcrResponse
from app.vision.model_profiles import recommended_model_profiles


def create_vision_router(get_context: Callable[[], AppContext]) -> APIRouter:
    router = APIRouter(prefix="/vision", tags=["vision"])

    @router.get("/models", response_model=list[ModelProfile])
    def models() -> list[ModelProfile]:
        return recommended_model_profiles()

    @router.get("/illegal-parking", response_model=list[IllegalParkingEvent])
    def illegal_parking(context: AppContext = Depends(get_context)) -> list[IllegalParkingEvent]:
        return context.vision.illegal_parking(camera_id=settings.default_camera_id, detections=[])

    @router.post("/ocr", response_model=OcrResponse)
    def ocr_placeholder(media_id: str = "latest") -> OcrResponse:
        return OcrResponse(
            media_id=media_id,
            text="",
            confidence=0.0,
            engine="not-configured",
        )

    return router
