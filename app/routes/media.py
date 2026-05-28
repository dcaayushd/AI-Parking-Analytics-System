from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile

from app.bootstrap import AppContext
from app.config import settings
from app.models import ImageAnalysisResponse, VideoAnalysisResponse
from app.services.media import MediaStorage


def create_media_router(get_context: Callable[[], AppContext]) -> APIRouter:
    router = APIRouter(prefix="/analysis", tags=["analysis"])
    storage = MediaStorage()

    @router.post("/image", response_model=ImageAnalysisResponse)
    async def analyze_image(
        file: Annotated[UploadFile, File()],
        camera_id: str = settings.default_camera_id,
        context: AppContext = Depends(get_context),
    ) -> ImageAnalysisResponse:
        try:
            path = await storage.save_upload(file, kind="image")
            return context.vision.analyze_image(
                path,
                camera_id=camera_id,
                source_filename=file.filename,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/video", response_model=VideoAnalysisResponse)
    async def analyze_video(
        file: Annotated[UploadFile, File()],
        camera_id: str = settings.default_camera_id,
        sample_every: Annotated[int, Query(ge=1, le=120)] = 5,
        max_frames: Annotated[int | None, Query(ge=1, le=20_000)] = 600,
        write_overlay: bool = True,
        context: AppContext = Depends(get_context),
    ) -> VideoAnalysisResponse:
        try:
            path = await storage.save_upload(file, kind="video")
            return context.vision.analyze_video(
                path,
                camera_id=camera_id,
                sample_every=sample_every,
                max_frames=max_frames,
                write_overlay=write_overlay,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router
