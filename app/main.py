from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal, cast

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.bootstrap import AppContext, build_context
from app.config import settings
from app.models import (
    AssistantQueryRequest,
    AssistantQueryResponse,
    Camera,
    CameraCreate,
    CameraHealth,
    CameraInfo,
    CaptureStartRequest,
    CaptureStatus,
    DwellSummary,
    EventFeedback,
    EventFeedbackRequest,
    HealthResponse,
    ModelProfile,
    ObservationBatchRequest,
    ObservationBatchResponse,
    OccupancyState,
    ParkingEvent,
    ParkingSlot,
    ParkingSlotCreate,
    SlotOccupancy,
    SystemPipelineResponse,
    SystemPipelineStage,
    TopDownLotView,
    UtilizationSummary,
)
from app.routes.analytics import create_analytics_router
from app.routes.media import create_media_router
from app.routes.vision import create_vision_router
from app.routes.vision_enhanced import create_enhanced_vision_router
from app.services.parking import InvalidObservation
from app.vision.model_profiles import recommended_model_profiles


def create_app(load_reference: bool = True, seed: bool | None = None) -> FastAPI:
    if seed is not None:
        load_reference = seed
    context = build_context(load_reference=load_reference)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        fastapi_app.state.context = context
        try:
            yield
        finally:
            for camera in context.parking.list_cameras():
                context.capture.stop(camera.id)

    app = FastAPI(
        title=settings.app_name,
        version=settings.version,
        description="Production AI parking analytics API.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allow_origins,
        allow_origin_regex=settings.cors_allow_origin_regex,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.context = context
    Path(settings.processed_dir).mkdir(parents=True, exist_ok=True)
    app.mount("/artifacts", StaticFiles(directory=settings.processed_dir), name="artifacts")

    # Mount /data to serve reference images and processed videos
    data_dir = Path("data")
    if data_dir.exists():
        app.mount("/data", StaticFiles(directory=str(data_dir)), name="data")

    @app.middleware("http")
    async def no_cache_generated_media(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        if request.url.path.startswith(("/artifacts/", "/data/processed/")):
            response.headers["Cache-Control"] = "no-store, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

    def get_context() -> AppContext:
        return cast(AppContext, app.state.context)

    app.include_router(create_media_router(get_context))
    app.include_router(create_analytics_router(get_context))
    app.include_router(create_vision_router(get_context))
    app.include_router(create_enhanced_vision_router(get_context))

    @app.get("/", tags=["system"])
    def root() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "docs": "/docs",
            "health": "/health",
        }

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        context = get_context()
        camera_statuses = [health.status for health in context.repository.camera_health.values()]
        status: Literal["ok", "degraded", "down"] = "ok"
        if camera_statuses and all(camera_status == "down" for camera_status in camera_statuses):
            status = "degraded"
        elif any(camera_status in {"degraded", "down"} for camera_status in camera_statuses):
            status = "degraded"
        return HealthResponse(
            service=settings.app_name,
            version=settings.version,
            status=status,
            environment=settings.app_env,
        )

    @app.get("/system/pipeline", response_model=SystemPipelineResponse, tags=["system"])
    def system_pipeline(context: AppContext = Depends(get_context)) -> SystemPipelineResponse:
        cameras = context.parking.list_cameras()
        camera = cameras[0] if cameras else None
        slots = context.parking.list_slots()
        states = context.parking.list_states()
        layout_version = slots[0].layout_version if slots else "unconfigured"
        classifier = context.vision.frame_analyzer.classifier
        model_version = classifier.version if classifier else context.vision.detector.model_version
        device = "cpu" if classifier else settings.inference_device
        detector_status = (
            "ready" if classifier or context.vision.detector.load_error is None else "fallback"
        )
        persistence = "Runtime state in memory; SQL schema and migrations are ready for deployment persistence"
        return SystemPipelineResponse(
            camera_id=camera.id if camera else "unconfigured",
            slots=len(slots),
            layout_version=layout_version,
            calibration_version=camera.calibration_version if camera else None,
            model_version=model_version,
            inference_device=device,
            database_url=settings.database_url,
            persistence=persistence,
            stages=[
                SystemPipelineStage(
                    name="AI Vision",
                    role=(
                        "Classify calibrated stalls from pixels and flag uncertain observations."
                        if classifier
                        else "Detect vehicles and combine detector evidence with calibrated slot polygons."
                    ),
                    status=detector_status,
                    detail=f"{model_version} on {device}",
                ),
                SystemPipelineStage(
                    name="Calibration",
                    role="Keep each physical parking stall as a polygon in camera coordinates.",
                    status="active" if slots else "missing",
                    detail=f"{len(slots)} slots, {layout_version}",
                ),
                SystemPipelineStage(
                    name="SQL Data",
                    role="Persist production events, tracks, analytics snapshots, and audit records when the database layer is enabled.",
                    status="schema-ready",
                    detail=settings.database_url,
                ),
                SystemPipelineStage(
                    name="Operations API",
                    role="Serve live slot state, utilization, events, WebSocket snapshots, and dashboard data.",
                    status="online",
                    detail=f"{len(states)} current slot states",
                ),
            ],
        )

    @app.get("/cameras", response_model=list[CameraInfo], tags=["cameras"])
    def list_cameras(
        site_id: str | None = None,
        context: AppContext = Depends(get_context),
    ) -> list[Camera]:
        return context.parking.list_cameras(site_id=site_id)

    @app.post("/cameras", response_model=CameraInfo, status_code=201, tags=["cameras"])
    def create_camera(
        request: CameraCreate,
        context: AppContext = Depends(get_context),
    ) -> Camera:
        return context.parking.create_camera(request)

    @app.get("/cameras/{camera_id}", response_model=CameraInfo, tags=["cameras"])
    def get_camera(camera_id: str, context: AppContext = Depends(get_context)) -> Camera:
        camera = context.repository.cameras.get(camera_id)
        if camera is None:
            raise HTTPException(status_code=404, detail=f"Unknown camera: {camera_id}")
        return camera

    @app.get("/cameras/{camera_id}/health", response_model=CameraHealth, tags=["cameras"])
    def get_camera_health(
        camera_id: str,
        context: AppContext = Depends(get_context),
    ) -> CameraHealth:
        health = context.repository.camera_health.get(camera_id)
        if health is None:
            raise HTTPException(status_code=404, detail=f"Unknown camera: {camera_id}")
        return health

    @app.get("/slots", response_model=list[ParkingSlot], tags=["slots"])
    def list_slots(
        site_id: str | None = None,
        zone_id: str | None = None,
        state: OccupancyState | None = None,
        camera_id: str | None = None,
        context: AppContext = Depends(get_context),
    ) -> list[ParkingSlot]:
        try:
            return context.parking.list_slots(
                site_id=site_id, zone_id=zone_id, state=state, camera_id=camera_id
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/slots", response_model=ParkingSlot, status_code=201, tags=["slots"])
    def create_slot(
        request: ParkingSlotCreate,
        context: AppContext = Depends(get_context),
    ) -> ParkingSlot:
        try:
            return context.parking.create_slot(request)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/slots/states", response_model=list[SlotOccupancy], tags=["slots"])
    def list_slot_states(
        site_id: str | None = None,
        context: AppContext = Depends(get_context),
    ) -> list[SlotOccupancy]:
        return context.parking.list_states(site_id=site_id)

    @app.get("/lot/topdown", response_model=TopDownLotView, tags=["slots"])
    def top_down_lot_view(
        site_id: str | None = None,
        context: AppContext = Depends(get_context),
    ) -> TopDownLotView:
        return context.parking.top_down_view(site_id=site_id)

    @app.get("/slots/{slot_id}", response_model=ParkingSlot, tags=["slots"])
    def get_slot(slot_id: str, context: AppContext = Depends(get_context)) -> ParkingSlot:
        slot = context.repository.slots.get(slot_id)
        if slot is None:
            raise HTTPException(status_code=404, detail=f"Unknown slot: {slot_id}")
        return slot

    @app.get("/slots/{slot_id}/state", response_model=SlotOccupancy, tags=["slots"])
    def get_slot_state(slot_id: str, context: AppContext = Depends(get_context)) -> SlotOccupancy:
        state = context.repository.occupancy.get(slot_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Unknown slot state: {slot_id}")
        return state

    @app.post("/observations", response_model=ObservationBatchResponse, tags=["vision"])
    def process_observations(
        request: ObservationBatchRequest,
        context: AppContext = Depends(get_context),
    ) -> ObservationBatchResponse:
        try:
            return context.parking.process_observations(request)
        except InvalidObservation as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/capture", response_model=list[CaptureStatus], tags=["capture"])
    def capture_statuses(context: AppContext = Depends(get_context)) -> list[CaptureStatus]:
        return context.capture.statuses()

    @app.post("/capture/start", response_model=CaptureStatus, tags=["capture"])
    def start_capture(
        request: CaptureStartRequest,
        context: AppContext = Depends(get_context),
    ) -> CaptureStatus:
        try:
            return context.capture.start(
                camera_id=request.camera_id,
                sample_every=request.sample_every,
                max_frames=request.max_frames,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/capture/{camera_id}/stop", response_model=CaptureStatus, tags=["capture"])
    def stop_capture(
        camera_id: str,
        context: AppContext = Depends(get_context),
    ) -> CaptureStatus:
        try:
            return context.capture.stop(camera_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/models/profiles", response_model=list[ModelProfile], tags=["vision"])
    def model_profiles() -> list[ModelProfile]:
        return recommended_model_profiles()

    @app.get("/events", response_model=list[ParkingEvent], tags=["events"])
    def list_events(
        slot_id: str | None = None,
        event_type: str | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        context: AppContext = Depends(get_context),
    ) -> list[ParkingEvent]:
        return context.parking.list_events(slot_id=slot_id, event_type=event_type, limit=limit)

    @app.get("/events/{event_id}", response_model=ParkingEvent, tags=["events"])
    def get_event(event_id: str, context: AppContext = Depends(get_context)) -> ParkingEvent:
        event = context.repository.events.get(event_id)
        if event is None:
            raise HTTPException(status_code=404, detail=f"Unknown event: {event_id}")
        return event

    @app.post("/events/{event_id}/feedback", response_model=EventFeedback, tags=["events"])
    def add_event_feedback(
        event_id: str,
        request: EventFeedbackRequest,
        context: AppContext = Depends(get_context),
    ) -> EventFeedback:
        try:
            return context.parking.add_feedback(event_id, request)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/analytics/utilization", response_model=UtilizationSummary, tags=["analytics"])
    def utilization(
        site_id: str | None = None,
        context: AppContext = Depends(get_context),
    ) -> UtilizationSummary:
        return context.analytics.utilization(site_id=site_id)

    @app.get("/analytics/dwell", response_model=list[DwellSummary], tags=["analytics"])
    def dwell(
        site_id: str | None = None,
        context: AppContext = Depends(get_context),
    ) -> list[DwellSummary]:
        return context.analytics.dwell(site_id=site_id)

    @app.post("/assistant/query", response_model=AssistantQueryResponse, tags=["assistant"])
    def assistant_query(
        request: AssistantQueryRequest,
        context: AppContext = Depends(get_context),
    ) -> AssistantQueryResponse:
        response = context.assistant.answer(request)
        if response.route == "security":
            raise HTTPException(status_code=400, detail=response.answer)
        return response

    @app.websocket("/ws/slots")
    async def slot_state_websocket(websocket: WebSocket) -> None:
        await websocket.accept()
        context = get_context()
        payload = [state.model_dump(mode="json") for state in context.parking.list_states()]
        await websocket.send_json({"type": "slot_state_snapshot", "states": payload})
        await websocket.close()

    return app


app = create_app()
