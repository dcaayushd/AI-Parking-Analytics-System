from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "AI Parking Analytics System"
    version: str = "0.1.0"
    app_env: str = "local"
    cors_allow_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    cors_allow_origin_regex: str | None = (
        r"https?://(localhost|127\.0\.0\.1|0\.0\.0\.0|"
        r"192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|"
        r"172\.(1[6-9]|2\d|3[0-1])\.\d+\.\d+)(:\d+)?"
    )
    database_url: str = "sqlite:///parking.db"
    postgres_url: str = "postgresql+psycopg://parking:parking@localhost:5432/parking"
    redis_url: str = "redis://localhost:6379/0"
    evidence_bucket: str = "parking-evidence"
    vision_config_version: str = Field(default="occupancy-v4", min_length=1)
    default_model_version: str = "vision-ensemble-prod-v1"
    event_debounce_seconds: float = 3.0
    occupancy_enter_threshold: float = 0.65
    occupancy_exit_threshold: float = 0.35
    default_site_id: str = "pklot-pucpr"
    default_camera_id: str = "pklot-pucpr-camera"
    default_layout_version: str = "pklot-pucpr-layout-v1"
    bootstrap_layout_path: str = "data/index_config/pklot-sample-layout.json"
    pklot_dataset_dir: str = "data/external/kaggle/blanderbuss-parking-lot-dataset"
    pklot_manifest_path: str = "data/processed/pklot/pklot_manifest.jsonl"
    realtime_sample_every: int = Field(default=5, ge=1)
    realtime_max_startup_seconds: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    slot_classifier_path: str | None = None
    yolo_model_path: str = "yolov8n.pt"
    yolo_confidence: float = 0.35
    yolo_iou: float = 0.5
    inference_device: str = "cpu"
    ai_occupied_overlap_threshold: float = 0.40
    ai_free_overlap_threshold: float = 0.05
    ai_no_detection_score_cap: float = 0.25
    ai_occupied_score_floor: float = 0.95
    ai_marginal_occupied_score_floor: float = 0.85
    ai_detection_min_confidence: float = 0.35
    ai_spillover_bbox_share_threshold: float = 0.12
    ai_spillover_score_cap: float = 0.60
    ai_empty_detector_edge_fallback_fraction: float = 0.10
    ai_detector_slot_coverage_fallback_ratio: float = 0.35
    allow_uncalibrated: bool = True
    auto_analyze_reference_on_startup: bool = True
    upload_dir: str = "data/raw/uploads"
    processed_dir: str = "data/processed"
    illegal_parking_iou_threshold: float = 0.05

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
