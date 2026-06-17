# AI Parking Analytics System

Production-shaped computer vision platform for parking operations. The system turns
parking-lot images, videos, and camera streams into slot-level occupancy, auditable events,
analytics, evidence, and operator-facing dashboards.

The local PUCPR demo has 100 annotated stalls and 111 supplemental polygons.
The standard path combines YOLO vehicle detections with OpenCV slot scoring. For calibrated
stalls, the optional `slot-cnn-v3` model scores rectified crops on the CPU. It checks
uncertain stalls with mirrored images and a wider view of neighboring spaces. If those
views disagree, the stall stays unknown. An optional corner
check can flag calls that rely on one edge. The single CNN and forest remain supported.
See the [training guide and measured results](evaluation/README.md) before enabling a model.

## Contents

- [What This Is](#what-this-is)
- [Core Capabilities](#core-capabilities)
- [Architecture](#architecture)
- [Runtime Data Flow](#runtime-data-flow)
- [Repository Layout](#repository-layout)
- [Quick Start](#quick-start)
- [Run The React Dashboard](#run-the-react-dashboard)
- [Analyze Images And Videos](#analyze-images-and-videos)
- [Docker](#docker)
- [API Surface](#api-surface)
- [Configuration](#configuration)
- [Data, Models, And Artifacts](#data-models-and-artifacts)
- [Calibration And Occupancy Logic](#calibration-and-occupancy-logic)
- [Events, Evidence, And Auditability](#events-evidence-and-auditability)
- [Analytics And Assistant](#analytics-and-assistant)
- [Evaluation, Testing, And Quality Gates](#evaluation-testing-and-quality-gates)
- [Production Deployment Notes](#production-deployment-notes)
- [Troubleshooting](#troubleshooting)
- [Documentation Map](#documentation-map)

## What This Is

This project is not just a demo that detects cars. It is the foundation of a parking
operations intelligence system:

- Operators get a live lot view with slot overlays, confidence, and state.
- Facility teams get utilization, dwell, turnover, entry/exit, heatmap, and prediction APIs.
- Enforcement workflows can flag illegal parking, blocked bays, overstays, and uncertain states.
- Developers get a typed FastAPI backend, test suite, observability hooks, evaluation scripts,
  and a production-oriented architecture.
- A guarded assistant layer exists for questions over docs, code, events, and analytics.

Important operating rule: uncertain vision results should become `unknown`, not confident
binary decisions. Production events must carry evidence, trace ID, model version, layout/config
version, confidence, and timestamp.

## Core Capabilities

- CCTV/IP stream, uploaded image, uploaded video, and batch-processing entry points.
- Calibrated parking-space polygons stored per camera/layout.
- YOLOv8-compatible vehicle detection when `ultralytics` is installed.
- OpenCV/edge-density fallback for local development and detector-miss cases.
- Pixel-level bounding-box to slot-polygon overlap scoring.
- Debounced occupancy finite-state machine with hysteresis.
- `free`, `occupied`, `unknown`, `blocked`, `reserved`, and `maintenance` state model.
- Event generation for arrival, departure, dwell update, and uncertain transitions.
- Camera health, quality, trace, metrics, and evidence hooks.
- REST APIs, WebSocket slot-state snapshot, static artifact serving, and React dashboard.
- SQL schema and migration path for SQLite/PostgreSQL-backed deployment.
- Redis, MinIO, PostgreSQL, Streamlit, React, and GPU Docker profiles.
- Offline PKLot evaluation by camera and weather, with optional release checks.

## Architecture

This README architecture reflects the runnable code, with the same layer shape described in
`SYSTEM_ARCHITECTURE.md`. The architecture file uses a generic 1920x1080, 8 columns x 15 rows
grid example. The current bootstrapped PKLot layout is 1280x720 with 100 annotated
spaces and 111 additional estimates, while `/vision/calibrate-grid` can generate 8x15 single-side or double-side grid
layouts for other lots.

```text
Parking sources
  - PKLot reference images and XML labels
  - uploaded images and videos
  - local video files
  - registered camera streams
        |
        v
FastAPI application: app/main.py
  - mounts /artifacts and /data
  - CORS and no-cache media middleware
  - media, analytics, vision, and enhanced vision routers
        |
        v
AppContext: app/bootstrap.py
  - ParkingRepository runtime state
  - ParkingService and OccupancyEngine
  - VisionPipeline
  - UnifiedVisionPipeline bridge
  - VisionIntegrationService, query executor, guardrails
  - Analytics, assistant, capture, websocket services
        |
        +----------------------------+-----------------------------+
        |                            |                             |
        v                            v                             v
Standard vision path          Enhanced vision path           Dashboard/API path
app/services/vision_pipeline  app/vision/unified_pipeline    frontend/react-dashboard
  - YOLOv8 detector             - AdvancedFrameAnalyzer         - App.tsx polls APIs
  - OpenCV frame analyzer       - IntelligentOccupancyEngine    - EnhancedCameraFeed
  - Optional slot classifier    - VehicleMetricsExtractor       - SVG slot overlays
  - slot scaling                - SpatialReasoner               - utilization chart
  - overlay renderer            - TemporalCoherence             - camera/list/map modes
        |                            |                             |
        +--------------+-------------+                             |
                       |                                           |
                       v                                           v
ParkingService / OccupancyEngine                         FastAPI REST and WebSocket
  - debounced state transitions                             - /lot/topdown
  - arrival/departure/unknown events                        - /analytics/*
  - camera health updates                                   - /vision/*
  - feedback capture                                        - /ws/slots
                       |
                       v
ParkingRepository runtime store
  - cameras, health, slots, occupancy, events, feedback
  - SQL schema and migrations ready for SQLite/PostgreSQL deployment
  - generated overlays and crops written under data/processed
```

### Component Interaction

```text
React 19 + TypeScript dashboard
  App.tsx
    - fetches /lot/topdown every 3 seconds
    - fetches /analytics/utilization every 3 seconds
    - requests /vision/auto-grid and /vision/calibrate-grid for uncalibrated views
    |
    v
  EnhancedCameraFeed.tsx
    - renders reference image/video from lot.reference_image_uri
    - draws SVG polygons from calibrated slot geometry
    - shows state, confidence, hover details, and grid stats
    |
    v
FastAPI backend
  - /analysis/image and /analysis/video run the standard vision path
  - /vision/health, /vision/metrics, /vision/traces expose enhanced vision status
  - /vision/analysis/{camera_id}, /vision/space/{slot_id}, /vision/query expose
    VisionIntegrationService data
  - /slots, /events, /observations, /capture, /assistant/query expose the broader
    production API surface
```

### Vision Processing Pipeline

```text
Frame input
  -> frame decode and optional sampling
  -> frame quality / OpenCV occupancy mask
  -> YOLOv8VehicleDetector when optional AI dependencies and weights are available
  -> camera-specific calibrated slot lookup
  -> slot geometry scaled to actual frame dimensions
  -> calibrated detector/edge fusion or the optional slot classifier
  -> OccupancyEngine hysteresis and debounce
  -> ParkingEvent emission when state transition is stable
  -> overlay image/video artifact
  -> enhanced bridge into UnifiedVisionPipeline and VisionIntegrationService
```

### Architecture Reality Check

| Area | Implemented behavior |
| --- | --- |
| Frontend | React 19 dashboard with camera feed, schematic map, list view, SVG overlays, polling, and auto-grid controls |
| Backend | FastAPI app with media, analytics, base vision, enhanced vision, events, capture, assistant, and WebSocket endpoints |
| Vision | YOLOv8-compatible detector, OpenCV fallback, optional CPU slot classifier, slot scaling, overlay generation, enhanced intelligence bridge |
| Occupancy | Runtime `ParkingService` uses `OccupancyEngine` thresholds and emits arrival, departure, and unknown events |
| Enhanced intelligence | `UnifiedVisionPipeline`, `AdvancedFrameAnalyzer`, `IntelligentOccupancyEngine`, `SpatialReasoner`, `TemporalCoherence`, and `VisionIntegrationService` are wired through `AppContext` |
| Persistence | Live app state is in `ParkingRepository`; SQL schema and migrations are present for SQLite/PostgreSQL deployment persistence |
| Observability | Vision traces, evidence collection, metrics collector, camera health, feedback, and `/system/pipeline` status are available |
| Production gap | Auth/RBAC, durable event workers, object-store evidence retention, and full SQL-backed runtime repositories are deployment work, not the current local default |

### Runtime Layers

| Layer | Purpose | Key Code |
| --- | --- | --- |
| Source | RTSP/video/image inputs and uploaded media | `app/services/media.py`, `app/services/capture.py` |
| Vision | Detection, slot mapping, fusion, tracking, occupancy | `app/vision/`, `app/services/vision_pipeline.py` |
| Events | Debounced transitions, feedback, audit fields | `app/services/parking.py`, `app/vision/events.py` |
| API | REST, WebSocket, static artifacts | `app/main.py`, `app/routes/` |
| Analytics | Utilization, dwell, heatmap, entry/exit, prediction | `app/analytics/`, `app/services/analytics.py` |
| Frontend | Operator dashboard and camera overlay view | `frontend/react-dashboard/`, `frontend/app.py` |
| Security | Guardrails, input validation, output filtering | `app/security/` |
| Observability | Traces, evidence, metrics, feedback, cost hooks | `app/observability/`, `observability/` |
| Evaluation | Golden data, offline eval, online monitor | `evaluation/` |
| Assistant | Guarded RAG and routing over system context | `app/services/assistant.py`, `app/components/`, `app/agents/` |

## Runtime Data Flow

There are three main runtime flows.

### Image And Video Analysis

```text
Client uploads image/video
  -> app/routes/media.py saves media under data/raw/uploads
  -> VisionPipeline.analyze_image or analyze_video
  -> YOLOv8VehicleDetector plus FrameAnalyzer
  -> calibrated slot scoring from image pixels
  -> ParkingService.process_observations
  -> ParkingRepository stores current states and events
  -> ParkingOverlayRenderer writes overlay artifacts
  -> API response returns detections, slot states, illegal-parking candidates,
     overlay URI, and trace ID
```

Uploaded filenames never trigger label lookup. With `SLOT_CLASSIFIER_PATH` unset,
the standard path uses the following rules.

- Detector overlap at or above `AI_OCCUPIED_OVERLAP_THRESHOLD` marks a slot occupied with
  at least the `AI_OCCUPIED_SCORE_FLOOR` score, subject to spillover and quality checks.
- Each vehicle box can support one bay. When two bays match equally well, both stay
  `unknown` unless a separate detection resolves the ambiguity.
- Without a clear match, the system checks contrast across the stall interior and within
  smaller tiles. This helps separate shadows and paint from vehicles missed by the detector.
- If the detector returns no vehicles but calibrated edge evidence strongly suggests a
  populated lot, the system records a calibrated-edge fallback model version.
- Upload image analysis, upload video analysis, real-time capture, and batch processing use
  the same fusion path.

### Dashboard Refresh

```text
React App.tsx
  -> GET /lot/topdown
  -> GET /analytics/utilization
  -> EnhancedCameraFeed renders reference_image_uri plus SVG polygons
  -> slot states update every 3 seconds
```

### Enhanced Vision Status And Queries

```text
VisionPipeline._process_intelligent_frame
  -> UnifiedVisionPipeline.process_frame
  -> AdvancedFrameAnalyzer and IntelligentOccupancyEngine
  -> VisionIntegrationService stores latest occupancy history
  -> /vision/analysis, /vision/space, /vision/query, /vision/metrics, /vision/traces
```

## Repository Layout

```text
app/
  main.py                  FastAPI application, middleware, root routes
  bootstrap.py             AppContext wiring and reference-layout loading
  config.py                Environment-driven settings
  models.py                Pydantic API/domain models
  repository.py            Local in-memory repository abstraction
  ai_models/               YOLOv8 adapter
  analytics/               Analytics engine
  components/              Retriever and reranker components
  routes/                  Media, analytics, vision route modules
  services/                Parking, vision, capture, assistant, RAG workflows
  security/                Input guards, content filters, vision guardrails
  tracking/                ByteTrack-compatible adapter
  utils/                   Geometry helpers
  vision/                  Calibration, detectors, occupancy, overlays, pipeline
  websocket/               WebSocket manager

frontend/
  react-dashboard/         React + Vite operator dashboard
  app.py                   Streamlit fallback dashboard

scripts/
  download_pklot_dataset.py  PKLot downloader and layout builder
  download_sample_data.py    Legacy sample-data downloader
  healthcheck.py             Local import/path validation
  migrate.py                 SQLite/PostgreSQL schema migration
  process_video.py           Batch video processing
  seed.py                    Local seed data

data/
  raw/                     Local uploads, camera references, videos
  processed/               Generated overlays, crops, manifests
  index_config/            Camera and slot layout JSON
  external/                Downloaded datasets

evaluation/
  golden_dataset.json      Golden evaluation inputs
  train_slot_classifier.py Train the CPU slot classifiers on PKLot
  offline_eval.py          Compare classifiers on matching frames and stalls
  online_monitor.py        Runtime monitoring skeleton

observability/             Generic trace, feedback, cost tracking
docs/                      Architecture, API, deployment docs
tests/                     API, vision, analytics, routing, cache tests
```

Generated media, local datasets, databases, model weights, secrets, and customer data should
stay out of git.

## Quick Start

### Requirements

- Python 3.11 or newer.
- Node.js 18 or newer for the React dashboard.
- Docker Desktop if using Docker Compose.
- Kaggle CLI and Kaggle API token only if downloading the PKLot dataset.
- Optional NVIDIA runtime if using the GPU Compose profile.

### 1. Create and activate a Python environment

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

### 2. Install backend dependencies

```bash
python3 -m pip install --upgrade pip
```

```bash
python3 -m pip install -e ".[dev]"
```

Install the optional AI detector dependencies only when you want the Ultralytics YOLOv8 path:

```bash
python3 -m pip install -e ".[ai]"
```

### 3. Download the default PKLot dataset and calibrated layout

```bash
python3 scripts/download_pklot_dataset.py \
  --dataset blanderbuss/parking-lot-dataset
```

The downloader writes:

```text
data/external/kaggle/blanderbuss-parking-lot-dataset/
data/processed/pklot/pklot_manifest.jsonl
data/index_config/pklot-sample-layout.json
```

The app boots from `data/index_config/pklot-sample-layout.json` when it exists. The Kaggle
dataset page lists the license as unknown, so verify rights before redistribution or training.

For a faster manifest smoke test, pass a small `--max-files` value to the downloader.

### Optional calibrated slot model

With the full dataset indexed, train and validate the two-view model from the repository root.
Training uses PyTorch and ONNX. Serving uses the regular OpenCV installation.

```bash
python3 -m pip install -e ".[train]"
python3 -m evaluation.train_slot_classifier --model multiscale
python3 -m evaluation.offline_eval --classifier models/slot-multiscale.yml
```

After validating the model on your cameras, set `SLOT_CLASSIFIER_PATH=models/slot-multiscale.yml`
in the server environment. The model file stays local. A fresh checkout needs training
or a provisioned artifact.

### 4. Initialize the database schema

The local API currently keeps live runtime state in memory, while `scripts/migrate.py` prepares
the SQL schema used by SQLite/PostgreSQL deployments.

```bash
python3 scripts/migrate.py
```

By default this creates `parking.db`. To run the migration against PostgreSQL:

```bash
docker compose up -d postgres
```

```bash
python3 scripts/migrate.py --database-url postgresql://parking:parking@localhost:5432/parking
```

If port `5432` is already in use:

```bash
POSTGRES_HOST_PORT=55432 docker compose up -d postgres
```

```bash
python3 scripts/migrate.py --database-url postgresql://parking:parking@localhost:55432/parking
```

### 5. Start the API

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Check the API:

```bash
curl http://127.0.0.1:8000/health
```

Open interactive API docs:

```text
http://127.0.0.1:8000/docs
```

### 6. Inspect the pipeline

```bash
curl http://127.0.0.1:8000/system/pipeline
```

This reports the loaded camera, slot count, layout version, detector status, inference device,
and runtime persistence status.

## Run The React Dashboard

Open a second terminal:

```bash
cd frontend/react-dashboard
```

```bash
npm install
```

```bash
npm run dev -- --host 0.0.0.0
```

Open:

```text
http://localhost:5173
```

The Vite app proxies `/api` and `/data`, so the browser can load API data and local media
without calling the backend host directly. The dashboard includes:

- Camera-feed mode with real image/video overlays.
- Schematic map mode.
- Slot list mode.
- Occupancy totals and confidence.
- Reference image and annotated-feed toggle when assets are present.

## Analyze Images And Videos

Analyze a PKLot image through the running API:

```bash
curl -F "file=@data/external/kaggle/blanderbuss-parking-lot-dataset/PKLot/PKLot/PUCPR/Sunny/2012-09-11/2012-09-11_15_27_08.jpg" \
  "http://127.0.0.1:8000/analysis/image"
```

Analyze a video:

```bash
curl -F "file=@data/raw/site-main/daylight_overhead.mp4" \
  "http://127.0.0.1:8000/analysis/video?sample_every=5&max_frames=600&write_overlay=true"
```

Run batch video processing from the CLI:

```bash
python3 scripts/process_video.py data/raw/site-main/daylight_overhead.mp4 \
  --overlay-output data/processed/overlays/daylight_overhead_annotated.mp4 \
  --api-url http://127.0.0.1:8000
```

Camera responses omit `stream_uri`. When updating a camera, omit this field to keep the
current source or send `null` to clear it. `GET /capture` reports live frame counts.
A worker blocked during shutdown reports `stopping: true` until it exits.

Start real-time capture for a registered camera:

```bash
curl -X POST http://127.0.0.1:8000/capture/start \
  -H "Content-Type: application/json" \
  -d '{"camera_id":"pklot-pucpr-camera","sample_every":5,"max_frames":600}'
```

Stop capture:

```bash
curl -X POST http://127.0.0.1:8000/capture/pklot-pucpr-camera/stop
```

## Docker

Start API, PostgreSQL, Redis, MinIO, and Streamlit dashboard:

```bash
docker compose up --build
```

Start the React dashboard profile:

```bash
docker compose --profile react up --build react-dashboard
```

Start the GPU API profile:

```bash
docker compose --profile gpu up --build api-gpu
```

Useful default ports:

| Service | URL |
| --- | --- |
| FastAPI | `http://127.0.0.1:8000` |
| FastAPI docs | `http://127.0.0.1:8000/docs` |
| React dashboard | `http://localhost:5173` |
| Streamlit dashboard | `http://localhost:8501` |
| PostgreSQL | `localhost:5432` |
| Redis | `localhost:6379` |
| MinIO API | `http://localhost:9000` |
| MinIO console | `http://localhost:9001` |

## API Surface

### System

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Service links |
| `GET` | `/health` | Service health and environment |
| `GET` | `/system/pipeline` | Loaded pipeline status |

### Cameras And Capture

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/cameras` | List registered cameras |
| `POST` | `/cameras` | Register a camera or source |
| `GET` | `/cameras/{camera_id}` | Get camera metadata |
| `GET` | `/cameras/{camera_id}/health` | Camera health metrics |
| `GET` | `/capture` | Capture worker statuses |
| `POST` | `/capture/start` | Start real-time capture |
| `POST` | `/capture/{camera_id}/stop` | Stop real-time capture |

### Slots And Observations

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/slots` | List calibrated parking slots |
| `POST` | `/slots` | Create a slot definition |
| `GET` | `/slots/states` | Current slot states |
| `GET` | `/slots/{slot_id}` | Slot metadata |
| `GET` | `/slots/{slot_id}/state` | Current state for one slot |
| `GET` | `/lot/topdown` | Dashboard-ready lot geometry and states |
| `POST` | `/observations` | Submit detector/tracker observations |
| `WS` | `/ws/slots` | Slot-state snapshot stream |

### Media And Vision

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/analysis/image` | Upload and analyze an image |
| `POST` | `/analysis/video` | Upload and analyze a video |
| `GET` | `/models/profiles` | Recommended model profiles |
| `GET` | `/vision/models` | Vision model profiles |
| `GET` | `/vision/illegal-parking` | Illegal-parking event candidates |
| `POST` | `/vision/ocr` | OCR placeholder endpoint |
| `GET` | `/vision/health` | Enhanced vision-system health |
| `GET` | `/vision/analysis/{camera_id}` | Latest camera analysis summary |
| `GET` | `/vision/space/{slot_id}` | Enhanced slot details |
| `POST` | `/vision/query` | Vision-aware query execution |
| `GET` | `/vision/traces` | Recent vision traces |
| `GET` | `/vision/metrics` | Vision metrics summary |
| `POST` | `/vision/calibrate-grid` | Generate a grid layout |
| `GET` | `/vision/auto-grid` | Suggest a grid layout |
| `GET` | `/vision/lot-view/{camera_id}` | Enhanced lot view |
| `GET` | `/vision/evidence/{slot_id}` | Occupancy evidence trail |

### Events, Analytics, Assistant

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/events` | List parking events |
| `GET` | `/events/{event_id}` | Event metadata and evidence |
| `POST` | `/events/{event_id}/feedback` | Operator feedback/correction |
| `GET` | `/analytics/utilization` | Current utilization summary |
| `GET` | `/analytics/dwell` | Dwell-time summary |
| `GET` | `/analytics/entry-exit` | Arrival/departure summary |
| `GET` | `/analytics/heatmap` | Occupied stall counts by camera and pixel cell. Accepts `site_id`, `camera_id` and `cell_size` (default 80 px) |
| `GET` | `/analytics/predictions/occupancy` | Occupancy prediction |
| `POST` | `/assistant/query` | Guarded assistant query |

## Configuration

Settings are defined in `app/config.py` and can be overridden with environment variables
or a local `.env` file.

| Variable | Default | Purpose |
| --- | --- | --- |
| `APP_NAME` | `AI Parking Analytics System` | Service name |
| `VERSION` | `0.1.0` | Service version |
| `APP_ENV` | `local` | Runtime environment |
| `DATABASE_URL` | `sqlite:///parking.db` | SQL database URL |
| `POSTGRES_URL` | `postgresql+psycopg://parking:parking@localhost:5432/parking` | PostgreSQL migration/deploy URL |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis URL |
| `EVIDENCE_BUCKET` | `parking-evidence` | Evidence object-store bucket |
| `DEFAULT_SITE_ID` | `pklot-pucpr` | Bootstrapped site |
| `DEFAULT_CAMERA_ID` | `pklot-pucpr-camera` | Bootstrapped camera |
| `BOOTSTRAP_LAYOUT_PATH` | `data/index_config/pklot-sample-layout.json` | Startup layout |
| `PKLOT_DATASET_DIR` | `data/external/kaggle/blanderbuss-parking-lot-dataset` | PKLot root |
| `YOLO_MODEL_PATH` | `yolov8n.pt` | Local weights, provisioned separately |
| `SLOT_CLASSIFIER_PATH` | unset | Path to an OpenCV slot CNN or forest artifact |
| `VISION_CONFIG_VERSION` | `occupancy-v4` | Event provenance, bump when changing site settings |
| `YOLO_CONFIDENCE` | `0.35` | Detector confidence threshold |
| `YOLO_IOU` | `0.5` | Detector NMS IoU |
| `INFERENCE_DEVICE` | `cpu` | `cpu`, `cuda`, or compatible runtime target |
| `REALTIME_SAMPLE_EVERY` | `5` | Capture sampling interval |
| `OCCUPANCY_ENTER_THRESHOLD` | `0.65` | FSM occupied threshold |
| `OCCUPANCY_EXIT_THRESHOLD` | `0.35` | FSM free threshold |
| `ALLOW_UNCALIBRATED` | `true` | Permit experimental uncalibrated analysis |
| `AUTO_ANALYZE_REFERENCE_ON_STARTUP` | `true` | Prime the local demo from a reference image |

AI fusion knobs:

| Variable | Default | Purpose |
| --- | --- | --- |
| `AI_OCCUPIED_OVERLAP_THRESHOLD` | `0.40` | Slot overlap treated as occupied |
| `AI_FREE_OVERLAP_THRESHOLD` | `0.05` | Low-overlap free threshold |
| `AI_NO_DETECTION_SCORE_CAP` | `0.25` | Max score with no detector evidence |
| `AI_OCCUPIED_SCORE_FLOOR` | `0.95` | Minimum score for strong occupied evidence |
| `AI_MARGINAL_OCCUPIED_SCORE_FLOOR` | `0.85` | Minimum score for marginal occupied evidence |
| `AI_DETECTION_MIN_CONFIDENCE` | `0.35` | Minimum detector confidence used in fusion |
| `AI_SPILLOVER_BBOX_SHARE_THRESHOLD` | `0.12` | Adjacent-slot spillover threshold |
| `AI_SPILLOVER_SCORE_CAP` | `0.60` | Cap for likely spillover matches |
| `AI_EMPTY_DETECTOR_EDGE_FALLBACK_FRACTION` | `0.10` | Edge fallback activation |
| `AI_DETECTOR_SLOT_COVERAGE_FALLBACK_RATIO` | `0.35` | Detector-miss fallback ratio |

## Data, Models, And Artifacts

| Path | Purpose | Git policy |
| --- | --- | --- |
| `data/raw/` | Local source images, videos, uploads | Ignored except `.gitkeep` |
| `data/processed/` | Overlays, crops, manifests, diagnostics | Ignored except `.gitkeep` |
| `data/index_config/` | Camera/slot layout JSON | Small configs can be committed |
| `data/external/` | Downloaded datasets | Ignored |
| `parking.db` | Local SQLite database | Ignored |
| `models/` and `yolov8n.pt` | Model weights | Ignored by policy |
| `evaluation/eval_results/` | Generated eval outputs | Ignored except `.gitkeep` |

Model/runtime notes:

- `ultralytics` and `torch` are optional. Without them, the service uses the OpenCV fallback.
- YOLO weights should not be committed. Store production weights in a registry or artifact store.
- If the YOLO weights are missing, inference uses OpenCV. The app does not download weights.
- Only the local reference demo seeds PKLot labels. Direct Python callers can explicitly replay
  adjacent annotations with `analyze_image(..., replay_pklot=True)` in local mode. Normal image
  analysis and evaluation use image pixels. Configuring a slot classifier disables demo seeding.
- In other environments the initial state is `unknown` until the first real observation.
- Generated overlays are served under `/artifacts` and `/data/processed` with no-cache headers.

## Calibration And Occupancy Logic

Slot layouts are camera-specific and versioned. A production layout should be built from a
representative frame and validated against multiple frames before it is used for operations.

Minimum calibration information:

- `camera_id`, `site_id`, frame width, frame height.
- Layout version and calibration version.
- Slot polygons in camera image coordinates.
- Slot metadata such as zone, type, active flag, and restrictions.
- Reference image or sample frame used for validation.

Grid calibration endpoint:

```bash
curl -X POST "http://127.0.0.1:8000/vision/calibrate-grid?columns=8&rows=15&sides=1&image_width=1920&image_height=1080"
```

Auto-grid suggestion endpoint:

```bash
curl "http://127.0.0.1:8000/vision/auto-grid?image_width=1920&image_height=1080&detected_spaces=120"
```

Production occupancy logic:

```text
free -> maybe_occupied -> occupied
occupied -> maybe_free -> free
any state -> unknown when quality is degraded or evidence is insufficient
```

In video and live capture, the slot classifier requires two consecutive usable samples
from the same session to confirm occupancy or end a confirmed stay. Pending changes
appear as `unknown`. Quality below 0.35 clears both streaks. Still images and detector
scores can switch immediately on strong evidence (at least 0.85 or at most 0.15 by default).
Dwell starts at the first confirmed occupied observation and survives temporary uncertainty.
An initially occupied stall starts a timer without producing an arrival event.

Use `GET /slots?camera_id=...` for a camera's polygons. Include `camera_id` in `POST /slots`
at multi-camera sites. Each slot ID is unique across the runtime. Replacing a polygon or layout
clears the previous state. Inference discards frames scored against a superseded layout.
Observation batches are validated before any slot is updated.
Each slot can appear once per frame. If supplied, `observed_at` must include a UTC offset and
advance for that slot. Duplicate slots, stale samples, and camera/layout mismatches return 422.

## Events, Evidence, And Auditability

Each parking transition records the camera, frame (when supplied), slot, previous and next
states, confidence, UTC timestamp, trace ID, and model, configuration, and layout versions.
`GET /events/{event_id}` returns the original score and quality in `evidence`. A supplied
`evidence_uri` is preserved. Otherwise the URI points to the event's inline evidence.
The in-memory repository loses events on restart. Durable storage and image retention
are separate deployment tasks.

`GET /analytics/entry-exit?camera_id=...` counts all retained arrivals and departures for
that camera, including events older than the most recent page.

Operator feedback is accepted through:

```text
POST /events/{event_id}/feedback
```

Feedback is intended to feed review queues, active learning, model evaluation, and audit reports.

## Analytics And Assistant

Analytics APIs currently expose:

- Current utilization.
- Dwell-time summaries.
- Entry/exit counts.
- Heatmap payloads.
- Simple occupancy prediction.

The assistant layer is intentionally guarded. It is meant to answer operational and developer
questions over safe context such as docs, source code, events, analytics summaries, evaluation
results, and runbooks. Unsafe or unsupported queries are routed through the security response path.

## Evaluation, Testing, And Quality Gates

For real slot-level metrics, run `python -m evaluation.offline_eval --per-group 5` after
indexing PKLot. The [evaluation guide](evaluation/README.md) covers training, camera holdouts,
and quality gates. The seed video manifest describes targets only.

Run the local healthcheck:

```bash
python3 scripts/healthcheck.py --local-only
```

Run all tests:

```bash
python3 -m pytest
```

Run focused vision regression tests:

```bash
python3 -m pytest tests/test_ai_occupancy.py tests/test_space_detector.py tests/test_frame_analyzer.py
```

Run API and production-surface tests:

```bash
python3 -m pytest tests/test_api.py tests/test_production_api.py
```

Run linting and typing:

```bash
ruff check .
```

```bash
mypy app
```

Build the React dashboard:

```bash
cd frontend/react-dashboard
```

```bash
npm run build
```

Suggested production quality gates:

- Golden dataset false-free and false-occupied rates do not regress.
- Unknown-state rate stays within expected bounds for each camera/weather condition.
- Event latency meets the p95 target.
- Camera-health and frame-quality degradation produce `unknown`, not false confidence.
- Operator correction rate does not spike after model or layout release.
- Every emitted production event has evidence, trace ID, model version, layout version, and timestamp.

## Production Deployment Notes

- Replace sample PKLot geometry with measured site-specific polygons.
- Keep layouts versioned. Never overwrite a published layout without retaining event history.
- Treat uncalibrated cameras as experimental unless explicitly approved.
- Use PostgreSQL for transactional state and Redis for live state/cache coordination.
- Store frames, crops, overlays, and clips in object storage rather than the repository.
- Pin model artifacts and record model metadata: name, version, class map, framework, input size,
  precision, training data, eval metrics, and deployment target.
- Use `INFERENCE_DEVICE=cuda` and the GPU Compose profile for NVIDIA acceleration.
- Add authentication, authorization, RBAC, retention, and customer-data controls before production exposure.
- Run model changes in shadow mode, canary them, then promote or roll back based on gates.
- Keep videos, customer imagery, model weights, secrets, and private data out of git.

## Troubleshooting

### The API starts but no PKLot slots appear

Check that the layout file exists:

```bash
ls data/index_config/pklot-sample-layout.json
```

If it is missing, rerun:

```bash
python3 scripts/download_pklot_dataset.py \
  --dataset blanderbuss/parking-lot-dataset
```

### Image analysis marks obvious occupied spaces as free

- Install optional AI dependencies with `python3 -m pip install -e ".[ai]"`.
- Confirm `YOLO_MODEL_PATH` points to an available model file.
- Check per-camera false-free rates with the [offline evaluator](evaluation/README.md).
- Inspect `/system/pipeline` to confirm whether the detector is running or in fallback mode.

### Dashboard shows stale overlays

- Hard refresh the browser.
- Regenerate overlays with the image/video analysis path or `scripts/process_video.py`.
- Generated media under `/artifacts` and `/data/processed` is served with no-cache headers,
  but old browser tabs can still retain stale state.

### PostgreSQL cannot bind port 5432

```bash
POSTGRES_HOST_PORT=55432 docker compose up -d postgres
```

```bash
python3 scripts/migrate.py --database-url postgresql://parking:parking@localhost:55432/parking
```

### Docker cannot connect

Start Docker Desktop, then rerun the Compose command.

### React dashboard cannot reach the API

- Confirm the API is running at `http://127.0.0.1:8000`.
- Start Vite with `npm run dev -- --host 0.0.0.0`.
- Use `http://localhost:5173`; Vite proxies `/api` and `/data`.
- Check `frontend/react-dashboard/vite.config.ts` if you changed ports.

## Documentation Map

| Document | Purpose |
| --- | --- |
| `MASTER_PLAN.md` | Product north star, architecture target, domain model, vision plan |
| `docs/architecture.md` | Runtime layers, critical flow, storage plan, failure modes |
| `docs/api-reference.md` | API contract and intended growth path |
| `docs/deployment.md` | Local, edge, cloud, and release strategy |
| `IMPLEMENTATION_GUIDE.md` | Current AI occupancy fusion implementation |
| `SYSTEM_ARCHITECTURE.md` | Detailed component and pipeline diagrams |
| `CAMERA_FEED_INTEGRATION.md` | Camera-feed dashboard integration details |
| `TESTING_GUIDE.md` | Manual and automated verification procedures |
| `AGENTS.md` | Repository instructions for AI coding agents |
