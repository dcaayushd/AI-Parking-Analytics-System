from dataclasses import dataclass, field
import logging
from pathlib import Path

from app.analytics.engine import ParkingAnalyticsEngine
from app.config import settings
from app.models import Camera, ParkingSlot
from app.repository import ParkingRepository
from app.services.analytics import AnalyticsService
from app.services.assistant import AssistantService
from app.services.capture import RealtimeCaptureManager
from app.services.parking import ParkingService
from app.services.vision_pipeline import VisionPipeline
from app.services.vision_integration import (
    VisionIntegrationService,
    AnalyticsIntegrationService,
    QueryExecutionService,
)
from app.security.vision_guardrails import VisionSecurityGuardrails, VisionInputGuard
from app.vision.vision_config import default_orchestrator
from app.websocket.manager import WebSocketManager


logger = logging.getLogger(__name__)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass
class AppContext:
    repository: ParkingRepository
    parking: ParkingService
    analytics: AnalyticsService
    analytics_engine: ParkingAnalyticsEngine
    assistant: AssistantService
    capture: RealtimeCaptureManager
    vision: VisionPipeline
    websocket: WebSocketManager

    # New intelligent vision components
    vision_pipeline: object  # UnifiedVisionPipeline
    vision_integration: VisionIntegrationService
    analytics_integration: AnalyticsIntegrationService
    vision_query_executor: QueryExecutionService
    vision_security: VisionSecurityGuardrails
    vision_input_guard: VisionInputGuard
    parking_spaces: dict[str, ParkingSlot] = field(default_factory=dict)


def build_context(load_reference: bool = True) -> AppContext:
    repository = ParkingRepository()
    if load_reference:
        repository.load_reference_layout()

    analytics = AnalyticsService(repository)
    analytics_engine = ParkingAnalyticsEngine()
    parking = ParkingService(repository)
    assistant = AssistantService(repository, analytics)
    capture = RealtimeCaptureManager(repository, parking)
    websocket = WebSocketManager()

    # Initialize new intelligent vision components
    vision_integration = VisionIntegrationService()  # type: ignore[no-untyped-call]
    analytics_integration = AnalyticsIntegrationService()  # type: ignore[no-untyped-call]
    vision_query_executor = QueryExecutionService(vision_integration)
    vision_security = VisionSecurityGuardrails()  # type: ignore[no-untyped-call]
    vision_input_guard = VisionInputGuard()  # type: ignore[no-untyped-call]

    vision = VisionPipeline(
        repository,
        parking,
        unified_pipeline=default_orchestrator.pipeline,
        vision_integration=vision_integration,
    )
    if (
        load_reference
        and settings.app_env == "local"
        and settings.auto_analyze_reference_on_startup
    ):
        _prime_reference_image_states(repository, vision)

    # Build parking spaces cache from repository
    parking_spaces = {slot.id: slot for slot in repository.slots.values()}

    return AppContext(
        repository=repository,
        parking=parking,
        analytics=analytics,
        analytics_engine=analytics_engine,
        assistant=assistant,
        capture=capture,
        vision=vision,
        websocket=websocket,
        # New components
        vision_pipeline=default_orchestrator.pipeline,
        vision_integration=vision_integration,
        analytics_integration=analytics_integration,
        vision_query_executor=vision_query_executor,
        vision_security=vision_security,
        vision_input_guard=vision_input_guard,
        parking_spaces=parking_spaces,
    )


def _prime_reference_image_states(
    repository: ParkingRepository,
    vision: VisionPipeline,
) -> None:
    for camera in repository.cameras.values():
        image_path = _local_reference_image_path(camera)
        if image_path is None:
            continue
        try:
            vision.analyze_image(
                image_path,
                camera_id=camera.id,
                is_reference=True,
                replay_pklot=(
                    not settings.slot_classifier_path
                    and camera.site_id.startswith("pklot-")
                    and image_path.with_suffix(".xml").is_file()
                ),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not prime reference occupancy for %s from %s: %s",
                camera.id,
                image_path,
                exc,
            )


def _local_reference_image_path(camera: Camera) -> Path | None:
    candidates = [camera.reference_image_uri, camera.stream_uri]
    for candidate in candidates:
        path = _local_path_from_uri(candidate)
        if path is None or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.exists():
            return path
    return None


def _local_path_from_uri(uri: str | None) -> Path | None:
    if not uri:
        return None
    if uri.startswith("file://"):
        return Path(uri.removeprefix("file://")).expanduser()
    if uri.startswith("/data/"):
        return Path(uri.removeprefix("/")).expanduser()
    if uri.startswith("data/"):
        return Path(uri).expanduser()
    return None
