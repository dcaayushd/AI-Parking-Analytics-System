CREATE TABLE IF NOT EXISTS cameras (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  site_id TEXT NOT NULL,
  stream_uri TEXT,
  calibration_version TEXT,
  frame_width DOUBLE PRECISION,
  frame_height DOUBLE PRECISION,
  reference_image_uri TEXT,
  enabled BOOLEAN NOT NULL DEFAULT TRUE,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS parking_slots (
  id TEXT PRIMARY KEY,
  site_id TEXT NOT NULL,
  zone_id TEXT NOT NULL,
  slot_type TEXT NOT NULL DEFAULT 'standard',
  polygon JSONB NOT NULL,
  layout_version TEXT NOT NULL,
  active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS slot_occupancy_states (
  slot_id TEXT PRIMARY KEY REFERENCES parking_slots(id),
  state TEXT NOT NULL,
  confidence DOUBLE PRECISION NOT NULL,
  camera_id TEXT NOT NULL REFERENCES cameras(id),
  layout_version TEXT NOT NULL,
  model_version TEXT NOT NULL,
  trace_id TEXT NOT NULL,
  evidence_uri TEXT,
  observed_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS occupancy_events (
  id TEXT PRIMARY KEY,
  slot_id TEXT NOT NULL REFERENCES parking_slots(id),
  event_type TEXT NOT NULL,
  previous_state TEXT NOT NULL,
  next_state TEXT NOT NULL,
  confidence DOUBLE PRECISION NOT NULL,
  trace_id TEXT NOT NULL,
  evidence_uri TEXT,
  occurred_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS vehicle_tracks (
  id BIGSERIAL PRIMARY KEY,
  track_id INTEGER NOT NULL,
  camera_id TEXT NOT NULL REFERENCES cameras(id),
  class_name TEXT NOT NULL,
  confidence DOUBLE PRECISION NOT NULL,
  bbox JSONB NOT NULL,
  center_x DOUBLE PRECISION NOT NULL,
  center_y DOUBLE PRECISION NOT NULL,
  observed_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS analytics_snapshots (
  id BIGSERIAL PRIMARY KEY,
  site_id TEXT NOT NULL,
  occupied_slots INTEGER NOT NULL,
  total_slots INTEGER NOT NULL,
  utilization_rate DOUBLE PRECISION NOT NULL,
  payload JSONB NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS illegal_parking_events (
  id TEXT PRIMARY KEY,
  camera_id TEXT NOT NULL REFERENCES cameras(id),
  class_name TEXT NOT NULL,
  confidence DOUBLE PRECISION NOT NULL,
  bbox JSONB NOT NULL,
  reason TEXT NOT NULL,
  observed_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS event_feedback (
  id BIGSERIAL PRIMARY KEY,
  event_id TEXT NOT NULL REFERENCES occupancy_events(id),
  reviewer_id TEXT NOT NULL,
  accepted BOOLEAN NOT NULL,
  correction TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_parking_slots_site ON parking_slots(site_id);
CREATE INDEX IF NOT EXISTS idx_states_camera_time
  ON slot_occupancy_states(camera_id, observed_at DESC);
CREATE INDEX IF NOT EXISTS idx_events_slot_time ON occupancy_events(slot_id, occurred_at DESC);
CREATE INDEX IF NOT EXISTS idx_vehicle_tracks_camera_time ON vehicle_tracks(camera_id, observed_at DESC);
CREATE INDEX IF NOT EXISTS idx_illegal_camera_time ON illegal_parking_events(camera_id, observed_at DESC);
CREATE INDEX IF NOT EXISTS idx_feedback_event ON event_feedback(event_id);
