# Architecture

## Runtime Layers

1. Source layer: RTSP cameras, uploaded videos, batch image folders, and synthetic test clips.
2. Ingestion layer: validates stream health, samples frames, timestamps frames, buffers outages.
3. Vision layer: calibration, detection, tracking, slot mapping, and occupancy state transitions.
4. Event layer: emits arrivals, departures, dwell updates, violations, and uncertain states.
5. Data layer: evidence object storage, event store, analytics warehouse, indexes, and feedback.
6. API layer: FastAPI endpoints and WebSocket streams.
7. UI layer: operator dashboard, calibration screens, analytics, review queue, assistant.
8. Assistant layer: guarded RAG over docs, code, events, and analytics.
9. Ops layer: evaluation, observability, cost tracking, deployment automation, and rollback.

## Critical Flow

```text
Frame -> quality check -> detector -> tracker -> calibrated slot mapper
      -> occupancy engine -> event emitter -> evidence store -> API/UI/analytics
```

## Production Rules

- Slot layouts are versioned and camera-specific.
- Occupancy requires temporal smoothing.
- Degraded camera quality produces `unknown`.
- Every event carries `trace_id`, `model_version`, `layout_version`, confidence, and evidence URI.
- Operator corrections are persisted as feedback and routed into active learning.

## Storage Plan

- Postgres: cameras, slots, layouts, users, events, feedback, audit logs.
- Redis: short-lived cache, live slot state, stream coordination.
- Object storage: frame crops, overlays, short clips, evaluation artifacts.
- Warehouse/time-series store: utilization, dwell, turnover, model metrics.
- Vector/keyword index: docs, code, runbooks, events, and evaluation summaries.

## Model Deployment

The detector interface hides the backend. A model can run through PyTorch during research, ONNX for portable inference, TensorRT for NVIDIA edge devices, or another optimized runtime as long as it returns the same typed detections.

## Failure Modes

- Camera down: preserve last known state as stale and raise health event.
- Camera degraded: emit `unknown` states instead of false occupancy.
- Model degraded: route events to review queue and compare against champion.
- Queue delayed: keep buffering at edge and expose latency in health metrics.
- Calibration changed: publish a new layout version and retain old event evidence.
