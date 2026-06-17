from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field


class OccupancyState(str, Enum):
    free = "free"
    occupied = "occupied"
    blocked = "blocked"
    reserved = "reserved"
    unknown = "unknown"
    maintenance = "maintenance"


class HealthResponse(BaseModel):
    service: str
    version: str
    status: Literal["ok", "degraded", "down"]
    environment: str
    checked_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Point(BaseModel):
    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)


class Polygon(BaseModel):
    points: list[Point] = Field(min_length=3)


class CameraInfo(BaseModel):
    id: str
    name: str
    site_id: str
    calibration_version: str | None = None
    frame_width: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    frame_height: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    reference_image_uri: str | None = None
    enabled: bool = True


class Camera(CameraInfo):
    stream_uri: str | None = Field(default=None, repr=False)


class CameraCreate(Camera):
    """A stream URI is write-only in the camera API."""


class CameraHealth(BaseModel):
    camera_id: str
    status: Literal["ok", "degraded", "down"]
    frame_rate: float = Field(ge=0.0)
    blur_score: float = Field(ge=0.0, le=1.0)
    brightness_score: float = Field(ge=0.0, le=1.0)
    unknown_state_rate: float = Field(ge=0.0, le=1.0)
    last_frame_at: datetime | None = None
    reason: str = "No frames processed yet."


class ParkingSlot(BaseModel):
    id: str
    camera_id: str | None = None
    site_id: str
    zone_id: str
    polygon: Polygon
    slot_type: str = "standard"
    layout_version: str
    active: bool = True


class ParkingSlotView(BaseModel):
    slot_id: str
    site_id: str
    zone_id: str
    slot_type: str
    polygon: Polygon
    state: OccupancyState
    confidence: float = Field(ge=0.0, le=1.0)
    camera_id: str | None
    layout_version: str
    observed_at: datetime | None


class TopDownLotView(BaseModel):
    site_id: str | None
    width: float
    height: float
    reference_image_uri: str | None = None
    slots: list[ParkingSlotView]


class ParkingSlotCreate(BaseModel):
    id: str
    camera_id: str | None = None
    site_id: str
    zone_id: str
    polygon: Polygon
    slot_type: str = "standard"
    layout_version: str
    active: bool = True


class Detection(BaseModel):
    frame_id: str
    camera_id: str
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_xyxy: tuple[float, float, float, float]
    model_version: str
    observed_at: datetime


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class VehicleDetection(BaseModel):
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    track_id: int | None = None


class ImageAnalysisResponse(BaseModel):
    image_id: str
    width: int
    height: int
    detections: list[VehicleDetection]
    slot_states: list[SlotOccupancy]
    illegal_parking: list["IllegalParkingEvent"]
    overlay_uri: str | None = None
    trace_id: str


class VideoAnalysisResponse(BaseModel):
    video_id: str
    frames_read: int
    frames_processed: int
    detections: int
    events: list[ParkingEvent]
    overlay_uri: str | None = None
    trace_id: str


class VehicleTrack(BaseModel):
    track_id: int
    camera_id: str
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    center_x: float
    center_y: float
    observed_at: datetime


class EntryExitSummary(BaseModel):
    camera_id: str | None
    entries: int
    exits: int
    net_count: int


class HeatmapCell(BaseModel):
    camera_id: str | None = None
    x: float
    y: float
    intensity: float = Field(ge=0.0)


class HeatmapResponse(BaseModel):
    site_id: str | None
    cells: list[HeatmapCell]


class IllegalParkingEvent(BaseModel):
    id: str
    trace_id: str
    model_version: str
    config_version: str
    evidence_uri: str
    camera_id: str
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    reason: str
    observed_at: datetime


class OcrResponse(BaseModel):
    media_id: str
    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    engine: str


class OccupancyPrediction(BaseModel):
    site_id: str | None
    horizon_minutes: int
    predicted_occupancy_rate: float = Field(ge=0.0, le=1.0)
    method: str


class SlotOccupancy(BaseModel):
    slot_id: str
    is_reference: bool = False
    occupied_since: AwareDatetime | None = None
    state: OccupancyState
    confidence: float = Field(ge=0.0, le=1.0)
    camera_id: str
    layout_version: str
    model_version: str
    trace_id: str
    evidence_uri: str | None = None
    observed_at: datetime


FusionSource = Literal[
    "edge_only",
    "ai_occupied",
    "ai_suppressed",
    "ai_marginal",
    "ai_ambiguous",
    "texture_review",
    "slot_classifier",
    "pklot_label",
]


class SlotTexture(BaseModel):
    mean_gray: float = Field(ge=0.0, le=255.0)
    contrast: float = Field(ge=0.0, le=255.0)
    local_contrast: float = Field(ge=0.0, le=255.0)


class SlotObservationInput(BaseModel):
    slot_id: str
    occupancy_score: float = Field(ge=0.0, le=1.0)
    quality_score: float = Field(ge=0.0, le=1.0)
    edge_score: float | None = Field(default=None, ge=0.0, le=1.0)
    detection_overlap: float | None = Field(default=None, ge=0.0, le=1.0)
    detection_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    fusion_source: FusionSource | None = None
    texture: SlotTexture | None = None
    confirmation_stream_id: str | None = Field(default=None, min_length=1, max_length=128)
    evidence_uri: str | None = None
    observed_at: AwareDatetime | None = None


class ObservationBatchRequest(BaseModel):
    camera_id: str
    frame_id: str | None = None
    model_version: str | None = None
    layout_version: str | None = None
    observations: list[SlotObservationInput] = Field(min_length=1)
    blur_score: float | None = Field(default=None, ge=0.0, le=1.0)
    brightness_score: float | None = Field(default=None, ge=0.0, le=1.0)


class ParkingEvent(BaseModel):
    id: str
    camera_id: str
    frame_id: str | None
    model_version: str
    layout_version: str
    config_version: str
    evidence: SlotObservationInput
    slot_id: str
    event_type: Literal["arrival", "departure", "dwell_update", "violation", "unknown"]
    previous_state: OccupancyState
    next_state: OccupancyState
    confidence: float = Field(ge=0.0, le=1.0)
    trace_id: str
    evidence_uri: str
    occurred_at: datetime


class ObservationBatchResponse(BaseModel):
    camera_id: str
    frame_id: str | None
    states: list[SlotOccupancy]
    events: list[ParkingEvent]
    trace_id: str


class EventFeedbackRequest(BaseModel):
    reviewer_id: str
    accepted: bool
    correction: str | None = None


class EventFeedback(BaseModel):
    event_id: str
    reviewer_id: str
    accepted: bool
    correction: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class UtilizationSummary(BaseModel):
    site_id: str | None
    total_slots: int
    occupied_slots: int
    free_slots: int
    blocked_slots: int
    reserved_slots: int
    unknown_slots: int
    utilization_rate: float = Field(ge=0.0, le=1.0)


class DwellSummary(BaseModel):
    slot_id: str
    state: OccupancyState
    dwell_seconds: float
    since: datetime | None = None


class AssistantQueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=20_000)
    site_id: str | None = None


class AssistantQueryResponse(BaseModel):
    answer: str
    route: str
    sources: list[str]
    cached: bool = False
    guard_reason: str
    trace_id: str


class CaptureStartRequest(BaseModel):
    camera_id: str
    sample_every: int | None = Field(default=None, ge=1)
    max_frames: int | None = Field(default=None, ge=1)


class CaptureStatus(BaseModel):
    camera_id: str
    running: bool
    stopping: bool = False
    frames_read: int = 0
    frames_processed: int = 0
    events_emitted: int = 0
    last_error: str | None = None
    started_at: datetime | None = None
    updated_at: datetime | None = None


class ModelProfile(BaseModel):
    id: str
    purpose: str
    model_family: str
    runtime: str
    target: str
    notes: str


class SystemPipelineStage(BaseModel):
    name: str
    role: str
    status: str
    detail: str


class SystemPipelineResponse(BaseModel):
    camera_id: str
    slots: int
    layout_version: str
    calibration_version: str | None
    model_version: str
    inference_device: str
    database_url: str
    persistence: str
    stages: list[SystemPipelineStage]


ImageAnalysisResponse.model_rebuild()
