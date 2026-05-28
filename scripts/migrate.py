from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings  # noqa: E402


SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  site_id TEXT NOT NULL,
  stream_uri TEXT,
  calibration_version TEXT,
  frame_width REAL,
  frame_height REAL,
  reference_image_uri TEXT,
  enabled INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS parking_slots (
  id TEXT PRIMARY KEY,
  site_id TEXT NOT NULL,
  zone_id TEXT NOT NULL,
  slot_type TEXT NOT NULL DEFAULT 'standard',
  polygon TEXT NOT NULL,
  layout_version TEXT NOT NULL,
  active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS slot_occupancy_states (
  slot_id TEXT PRIMARY KEY REFERENCES parking_slots(id),
  state TEXT NOT NULL,
  confidence REAL NOT NULL,
  camera_id TEXT NOT NULL REFERENCES cameras(id),
  layout_version TEXT NOT NULL,
  model_version TEXT NOT NULL,
  trace_id TEXT NOT NULL,
  evidence_uri TEXT,
  observed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS occupancy_events (
  id TEXT PRIMARY KEY,
  slot_id TEXT NOT NULL REFERENCES parking_slots(id),
  event_type TEXT NOT NULL,
  previous_state TEXT NOT NULL,
  next_state TEXT NOT NULL,
  confidence REAL NOT NULL,
  trace_id TEXT NOT NULL,
  evidence_uri TEXT,
  occurred_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vehicle_tracks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  track_id INTEGER NOT NULL,
  camera_id TEXT NOT NULL REFERENCES cameras(id),
  class_name TEXT NOT NULL,
  confidence REAL NOT NULL,
  bbox TEXT NOT NULL,
  center_x REAL NOT NULL,
  center_y REAL NOT NULL,
  observed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analytics_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  site_id TEXT NOT NULL,
  occupied_slots INTEGER NOT NULL,
  total_slots INTEGER NOT NULL,
  utilization_rate REAL NOT NULL,
  payload TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS illegal_parking_events (
  id TEXT PRIMARY KEY,
  camera_id TEXT NOT NULL REFERENCES cameras(id),
  class_name TEXT NOT NULL,
  confidence REAL NOT NULL,
  bbox TEXT NOT NULL,
  reason TEXT NOT NULL,
  observed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS event_feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id TEXT NOT NULL REFERENCES occupancy_events(id),
  reviewer_id TEXT NOT NULL,
  accepted INTEGER NOT NULL,
  correction TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_parking_slots_site ON parking_slots(site_id);
CREATE INDEX IF NOT EXISTS idx_states_camera_time
  ON slot_occupancy_states(camera_id, observed_at DESC);
CREATE INDEX IF NOT EXISTS idx_events_slot_time ON occupancy_events(slot_id, occurred_at DESC);
CREATE INDEX IF NOT EXISTS idx_vehicle_tracks_camera_time
  ON vehicle_tracks(camera_id, observed_at DESC);
CREATE INDEX IF NOT EXISTS idx_illegal_camera_time
  ON illegal_parking_events(camera_id, observed_at DESC);
CREATE INDEX IF NOT EXISTS idx_feedback_event ON event_feedback(event_id);
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--database-url",
        default=settings.database_url,
        help="Database URL. Defaults to DATABASE_URL/settings.database_url.",
    )
    args = parser.parse_args()

    database_url = args.database_url
    if database_url.startswith("sqlite:///"):
        migrate_sqlite(database_url)
        return
    if database_url.startswith(("postgresql://", "postgresql+psycopg://")):
        migrate_postgres(database_url)
        return
    raise SystemExit(f"Unsupported database URL for migration: {database_url}")


def migrate_sqlite(database_url: str) -> None:
    raw_path = database_url.removeprefix("sqlite:///")
    database_path = Path(raw_path)
    if not database_path.is_absolute():
        database_path = PROJECT_ROOT / database_path
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        connection.executescript(SQLITE_SCHEMA)
        connection.commit()
    print(f"Applied SQLite schema: {database_path}")


def migrate_postgres(database_url: str) -> None:
    schema_path = PROJECT_ROOT / "app/database/schema.sql"
    try:
        import psycopg
    except ModuleNotFoundError as exc:
        raise SystemExit("Install project dependencies first: pip install -e .") from exc

    dsn = database_url.replace("postgresql+psycopg://", "postgresql://")
    try:
        with psycopg.connect(dsn) as connection:
            with connection.cursor() as cursor:
                cursor.execute(schema_path.read_text(encoding="utf-8"))
            connection.commit()
    except psycopg.OperationalError as exc:
        raise SystemExit(
            "Could not connect to PostgreSQL. Start a PostgreSQL server first, then rerun "
            "this command. For the project Docker setup: start Docker Desktop, run "
            "`docker compose up -d postgres`, wait until it is healthy, then run the "
            "migration again. For local-only development, use the default SQLite command: "
            "`python scripts/migrate.py`."
        ) from exc
    print(f"Applied PostgreSQL schema: {schema_path}")


if __name__ == "__main__":
    main()
