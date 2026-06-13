# Master Plan: AI Parking Analytics System

## 1. Executive Intent

Build a production AI vision platform that transforms parking-lot video into reliable, auditable, real-time parking intelligence. The system must work beyond demo conditions: multiple camera angles, changing light, shadows, rain, occlusion, imperfect calibration, network loss, model drift, and operator mistakes.

The reference repository at `https://github.com/tubakhxn/ai-parking-analytics` is a useful proof of concept. Its README describes an aerial/top-down parking management script using background subtraction, contour detection, YOLO, slot occupancy overlays, and output video generation. The repository is small: a `main.py`, `bounding_boxes.json`, YOLO weight files, a license, and a README. This plan keeps that core idea and replaces the demo architecture with a production system.

## 2. Product North Star

The product is not just "detect cars." It is a parking operations intelligence system.

Primary users:

- Operators monitoring live lots and garages.
- Facility managers optimizing utilization and staffing.
- Enforcement teams validating overstays, blocked bays, or restricted-zone violations.
- Data teams analyzing demand, revenue, turnover, and model quality.
- Developers and ML engineers maintaining camera, model, and deployment health.

Core user outcomes:

- Slot-level occupancy in real time with confidence and evidence.
- Historical utilization analytics by zone, camera, time, permit type, and event.
- Dwell time, turnover, and violation workflows.
- Multi-camera support with degraded-mode operation.
- Audit trail for every occupancy transition.
- Safe AI assistant over documentation, source code, events, and analytics.

## 3. Reference Gap Analysis

| Area | Reference baseline | Production target |
| --- | --- | --- |
| Runtime | Single script processing one video | FastAPI service, worker pipeline, queue-backed jobs, edge/cloud deployment |
| Detection | OpenCV heuristics plus YOLO | Model registry, detector abstraction, ensemble support, TensorRT/ONNX path, active learning loop |
| Slots | Auto-generated grid and simple JSON boxes | Camera-calibrated polygons, zone hierarchy, versioned layouts, visual calibration UI |
| Tracking | None or frame-local boxes | Multi-object tracking, temporal smoothing, dwell-time state machine |
| Occupancy | Per-frame overlap | Debounced finite-state machine with confidence, unknown state, and evidence links |
| Data | Video in, video out | Raw/processed/indexed data lake, event store, time-series metrics, label store |
| UI | Output video overlay | Live dashboard, alerting, analytics, calibration, review queue |
| API | None | REST/WebSocket APIs, typed schemas, auth, pagination, webhooks |
| Testing | None | Unit, integration, golden dataset, model eval, online monitoring |
| Observability | Console logs | Traces, metrics, camera health, model drift, cost tracking |
| Security | None | Input guard, content filter, output filter, auth, RBAC, retention policies |
| Agent context | None | CLAUDE.md, AGENTS.md, rules, skills, agents, MCP, hooks, ignored boundaries |

## 4. System Architecture

```text
Camera/Video Sources
        |
        v
Ingestion -> Frame Sampler -> Quality Gate -> Calibration/Homography
        |              |              |
        |              |              v
        |              |        Camera Health Metrics
        v              v
Detector Registry -> Vehicle Detection -> Multi-Object Tracking
        |                                  |
        v                                  v
Slot Geometry Store ----------------> Occupancy Engine
                                           |
                                           v
                                  Parking Event Stream
                                           |
        +----------------------------------+----------------------------------+
        |                                  |                                  |
        v                                  v                                  v
Live API/WebSocket                  Analytics Warehouse                Evidence Store
        |                                  |                                  |
        v                                  v                                  v
Operator UI                         Forecasting/Reports              Review/Label Queue
        |
        v
RAG Assistant over docs, code, events, analytics, and runbooks
```

## 5. Required Repository Anatomy

The project keeps every item requested in the prompt and adds vision-specific modules where the generic AI app layout was not enough.

```text
AI-Parking-Analytics-System/
  README.md
  MASTER_PLAN.md
  AGENTS.md
  CLAUDE.md
  CLAUDE.Local.md
  .claudeignore
  .gitignore
  mcp.json
  docker-compose.yml
  pyproject.toml

  app/
    __init__.py
    main.py
    config.py
    models.py
    Dockerfile
    components/
      __init__.py
      hybrid_retriever.py
      reranker.py
    services/
      __init__.py
      rag_pipeline.py
      semantic_cache.py
      conversation.py
      query_rewriter.py
      query_router.py
    prompts/
      __init__.py
      templates.py
      registry.py
    agents/
      __init__.py
      document_grader.py
      query_decomposer.py
      adaptive_router.py
    tools/
      __init__.py
      vector_search.py
      web_search.py
      code_search.py
    security/
      __init__.py
      input_guard.py
      content_filter.py
      output_filter.py
    vision/
      __init__.py
      calibration.py
      detectors.py
      events.py
      occupancy.py
      tracker.py

  evaluation/
    golden_dataset.json
    offline_eval.py
    online_monitor.py
    eval_results/
      .gitkeep

  observability/
    tracer.py
    feedback.py
    cost_tracker.py

  data/
    raw/
      .gitkeep
    processed/
      .gitkeep
    index_config/
      .gitkeep

  scripts/
    seed.py
    migrate.py
    healthcheck.py

  frontend/
    app.py
    requirements.txt
    Dockerfile
    static/
      .gitkeep

  tests/
    test_retrieval.py
    test_cache.py
    test_routing.py

  docs/
    architecture.md
    api-reference.md
    deployment.md

  claude/
    settings.json
    rules/
      code-style.md
      testing.md
    skills/
      review/
        SKILL.md
    agents/
      code-reviewer.md
    agent-memory/
      README.md

  worktrees/
    README.md

  plugins/
    README.md
```

## 6. Domain Model

Key entities:

- `Camera`: physical or virtual video source, location, geometry, calibration version, health state.
- `Zone`: lot, floor, aisle, row, reserved area, disabled-access area, EV charging area, loading area.
- `ParkingSlot`: polygon, slot type, constraints, associated cameras, active layout version.
- `Detection`: vehicle box/mask, class, confidence, model version, frame timestamp.
- `Track`: temporally linked detections with identity and state.
- `OccupancyState`: free, occupied, blocked, reserved, unknown, maintenance.
- `ParkingEvent`: arrival, departure, dwell update, violation, uncertain transition, camera degraded.
- `Evidence`: frame crop, overlay image, detector outputs, tracker state, model and config versions.
- `UserFeedback`: accepted/rejected/corrected event labels used for QA and active learning.

## 7. Vision ML Plan

### 7.1 Camera and Geometry

- Support fixed overhead, oblique CCTV, drone, and garage cameras.
- Require calibration per camera: intrinsic estimate when available, homography for ground-plane mapping, and slot polygon versioning.
- Store slot polygons in original image coordinates and normalized coordinates.
- Provide a calibration workflow: upload frame, mark lot corners, draw/edit slots, validate with sample frames, publish layout version.
- Reject uncalibrated cameras from production occupancy decisions unless explicitly marked as experimental.

### 7.2 Detection

- Start with a detector abstraction, not a hard-coded model.
- Support YOLO-family, RT-DETR-style, segmentation-assisted, and future detectors through the same interface.
- Use classes: car, motorcycle, bus, truck, van, bicycle where relevant.
- Add model registry metadata: model name, version, input size, precision, framework, class map, training dataset, eval metrics, deployment target.
- Use ONNX/TensorRT/OpenVINO where needed for edge inference.
- Keep classical CV as a fallback signal only, not the primary source of truth.

### 7.3 Tracking

- Use multi-object tracking so occupancy does not flicker when detection confidence drops.
- Track features: bounding box, mask, centroid in ground-plane coordinates, velocity, age, occlusion count, last seen time.
- Evaluate with IDF1/HOTA/MOTA where tracking labels exist.
- Do not require long-term vehicle identity unless a privacy-approved license-plate module is explicitly enabled.

### 7.4 Occupancy Engine

- Map detections/tracks to slot polygons using ground-plane intersection, centroid containment, and calibrated vehicle footprint.
- Use a temporal finite-state machine:
  - `free -> maybe_occupied -> occupied`
  - `occupied -> maybe_free -> free`
  - any state -> `unknown` when camera quality is degraded
- Use hysteresis thresholds by slot type and camera angle.
- Emit events only after debounce windows are satisfied.
- Preserve uncertainty instead of forcing binary results.

### 7.5 Edge Cases

- Shadows, glare, snow/rain, low light, camera shake, lens dirt.
- Partial occlusion by trees, poles, pedestrians, gates, and larger vehicles.
- Vehicles straddling slots, double parking, blocked aisles.
- Covered garages with low ceilings and repeated geometry.
- Lane traffic that crosses slots but does not park.
- Camera time drift and frame drops.

## 8. Data Strategy

Data layout:

- `data/raw/`: source videos, image snapshots, camera exports, synthetic clips, raw logs.
- `data/processed/`: sampled frames, crops, masks, labels, manifests, calibration assets.
- `data/index_config/`: vector indexes, keyword indexes, schema mappings, retention rules.

Dataset principles:

- Split by camera, date, weather, lighting, and site. Never randomly split adjacent frames across train/test.
- Keep negative examples: empty slots, shadows, pedestrians, lane traffic, maintenance cones.
- Version every label schema, slot layout, and model evaluation set.
- Use active learning from low-confidence events and operator corrections.
- Store evidence crops for every event used in evaluation.

## 9. Evaluation Plan

Offline metrics:

- Vehicle detection: precision, recall, mAP by class and camera type.
- Slot occupancy: precision, recall, F1, false-free rate, false-occupied rate.
- Event transitions: arrival/departure precision and recall, timestamp error.
- Dwell time: mean absolute error and 95th percentile error.
- Tracking: IDF1, HOTA, track fragmentation.
- Calibration: reprojection error and slot polygon stability.
- Latency: per-stage p50/p95/p99.

Online monitoring:

- Camera health: frame rate, blur, brightness, dropped frames, scene change.
- Model health: confidence distribution, unknown-state rate, disagreement between model and operator feedback.
- Business health: occupancy volatility, impossible transitions, stale lots.
- Cost health: GPU minutes, CPU minutes, tokens, storage growth, egress.

Golden dataset:

- Must include at least one clip per camera archetype.
- Must include hard cases, not just clean daytime scenes.
- Every release must compare against the last production model and the current champion.

## 10. RAG and Assistant Layer

The RAG modules from the requested tree are useful, but they should not be the core perception pipeline. They become the intelligence layer for:

- Asking operational questions: "Which zone had the most overstays yesterday?"
- Investigating incidents: "Show evidence for slot A-12 between 10:00 and 10:30."
- Explaining model behavior: "Why did the system mark this slot unknown?"
- Searching runbooks, API docs, code, calibration history, and evaluation results.
- Routing questions to vector search, SQL/time-series analytics, web search, or code search.

Components:

- `hybrid_retriever.py`: vector plus keyword search over docs, events, and code indexes.
- `reranker.py`: second-stage ranker for evidence quality.
- `rag_pipeline.py`: orchestrates rewrite, route, retrieve, rerank, guard, answer.
- `semantic_cache.py`: caches stable answers to reduce cost and latency.
- `conversation.py`: stores short-lived chat context with tenant boundaries.
- `query_rewriter.py`: expands ambiguous operator language.
- `query_router.py`: routes between analytics, vision evidence, docs, code, and web.
- `document_grader.py`: validates retrieved sources.
- `query_decomposer.py`: breaks multi-part questions into traceable subqueries.
- `adaptive_router.py`: learns which tool chain is most reliable by query type.

## 11. Security and Privacy

Guard layers:

- `input_guard.py`: rejects prompt injection, suspicious paths, unsupported file types, unsafe URLs, and oversized payloads.
- `content_filter.py`: prevents unsafe or irrelevant content from entering indexes and context windows.
- `output_filter.py`: redacts secrets, personal data, private URLs, and sensitive operational details.

Production controls:

- Tenant isolation by lot/site/customer.
- RBAC for operators, supervisors, admins, ML engineers, and auditors.
- Signed event evidence URLs with expiration.
- Configurable video retention by jurisdiction and customer policy.
- No license-plate recognition by default.
- Audit logs for calibration changes, model changes, event overrides, and data exports.
- Dependency scanning and image signing in CI/CD.

## 12. Observability

Trace every stage:

- `video.ingest`
- `frame.sample`
- `quality.check`
- `vision.detect`
- `vision.track`
- `slot.map`
- `occupancy.transition`
- `event.emit`
- `analytics.query`
- `rag.retrieve`
- `rag.rerank`
- `rag.answer`

Dashboards:

- Live camera health and dropped-frame map.
- Slot occupancy by zone and confidence.
- Model latency and error budget.
- Unknown-state rate by camera.
- Operator correction rate.
- Cost by tenant, camera, model, and assistant tool.

## 13. API Plan

API groups:

- `/health`: service and dependency status.
- `/cameras`: camera registration, calibration status, live health.
- `/slots`: slot geometry, state, layout version, zone hierarchy.
- `/events`: arrival/departure/violation/unknown events with evidence.
- `/analytics`: historical utilization, dwell, turnover, forecasts.
- `/assistant/query`: guarded natural-language access to docs, events, and analytics.
- `/feedback`: operator corrections and model review signals.

Streaming:

- WebSocket channel for live slot state changes.
- Optional webhook delivery for enterprise integrations.

## 14. Frontend Plan

Primary views:

- Live lot map with slot states, confidence, camera health, and evidence preview.
- Camera page with calibration, live frame, quality metrics, and model overlay.
- Analytics page with utilization, dwell, turnover, and violation trends.
- Review queue for uncertain events and model feedback.
- Assistant panel for natural-language operations and troubleshooting.
- Admin page for users, roles, sites, retention, model versions, and integrations.

Design posture:

- Dense operational UI, not a marketing page.
- Fast scanning over decoration.
- Stable layout for live updates; no shifting cards.
- Clear states: free, occupied, reserved, blocked, unknown, camera degraded.

## 15. Deployment Plan

Local development:

- `docker-compose.yml` with API, frontend, Postgres, Redis, object storage, and optional vector DB.
- Small sample videos and synthetic frames.
- CPU path for tests.

Edge deployment:

- Camera-adjacent worker with GPU/NPU when available.
- Local buffering during network loss.
- Model artifacts pinned by version.
- Store-and-forward event delivery.

Cloud deployment:

- API, dashboard, analytics, RAG, and admin services.
- Object storage for evidence.
- Warehouse/time-series database for analytics.
- Kubernetes or equivalent orchestration.

Release strategy:

- Blue/green or canary model rollouts by site.
- Shadow evaluation before model promotion.
- Automatic rollback on latency, unknown-state, or correction-rate regression.

## 16. Milestones

### Phase 0: Foundation

- Lock architecture, schemas, and repo anatomy.
- Create sample site config, camera config, and slot geometry format.
- Stand up API healthcheck, docs, tests, and CI.

### Phase 1: Single-Camera MVP

- Video ingestion from file/RTSP.
- Calibration file loading.
- Detector abstraction with one model backend.
- Slot occupancy engine with temporal smoothing.
- Basic event emission and overlay evidence.

### Phase 2: Operator Product

- Live dashboard.
- Slot editing and calibration UI.
- Event review queue.
- Feedback capture.
- Historical occupancy analytics.

### Phase 3: Production ML

- Golden dataset and offline evaluation.
- Model registry and version promotion.
- Active learning from operator corrections.
- Drift and quality monitoring.
- Edge-optimized inference path.

### Phase 4: Enterprise Platform

- Multi-tenant auth/RBAC.
- Webhooks and integrations.
- Audit logs and retention controls.
- SLA dashboards.
- Deployment automation.

### Phase 5: Intelligence Layer

- RAG assistant over docs, events, analytics, and code.
- Query routing and source grading.
- Semantic cache and cost controls.
- Guided troubleshooting workflows.

## 17. Quality Gates

Minimum gates before production:

- `pytest` passes.
- `ruff` and `mypy` pass for changed modules.
- Golden dataset regression is not worse than champion.
- Slot false-free rate is below the agreed safety threshold.
- p95 event latency meets the site SLA.
- Camera degradation produces `unknown`, not false confidence.
- Every event has trace ID, model version, config version, and evidence pointer.
- Security guards pass adversarial prompt and unsafe-file tests.

## 18. Claude Code and Agent Anatomy

The requested agent anatomy is included as first-class project infrastructure:

- `CLAUDE.md`: project brain, architecture, tech stack, conventions, workflow rules.
- `CLAUDE.Local.md`: personal overrides, local paths, debug shortcuts, private preferences.
- `claude/settings.json`: permissions, hooks, environment variables, allowed commands.
- `claude/rules/code-style.md`: code style rules.
- `claude/rules/testing.md`: testing rules.
- `claude/skills/review/SKILL.md`: reusable review expertise with YAML frontmatter.
- `claude/agents/code-reviewer.md`: isolated subagent definition.
- `claude/agent-memory/`: persistent knowledge across sessions.
- `worktrees/`: place for parallel task worktrees.
- `mcp.json`: external tool connections.
- `.claudeignore`: files the agent should never read.
- `plugins/`: bundled team distribution placeholder.

Hook policy from the brief:

- Blocking hooks: `PreToolUse`, `UserPromptSubmit`, `PermissionRequest`, `Stop`, `SubagentStop`, `PreCompact`.
- Informational hooks: `SessionStart`, `SessionEnd`, `PostToolUse`, `SubagentStart`, `Notification`, `FileChanged`.

Every hook should be deterministic. Hooks validate commands, run lightweight checks, or publish session notifications; they must not invent analysis or make model-only decisions.

## 19. Definition of Done

The system is production-ready when:

- It supports at least one real deployment with multiple cameras and versioned calibration.
- It provides slot-level state with confidence and traceable evidence.
- Operators can correct errors and those corrections feed evaluation.
- Every model release is measured against golden data and online behavior.
- The platform can explain, monitor, and roll back its decisions.
- Security, privacy, audit, and retention controls are implemented and tested.
- Documentation lets a new senior engineer operate, extend, and debug the system without tribal knowledge.
