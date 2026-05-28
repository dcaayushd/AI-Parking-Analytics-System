import sqlite3
from pathlib import Path

from scripts.migrate import migrate_sqlite


def test_sqlite_migration_creates_runtime_tables(tmp_path: Path) -> None:
    database_path = tmp_path / "parking.db"

    migrate_sqlite(f"sqlite:///{database_path}")

    with sqlite3.connect(database_path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'",
            )
        }

    assert "cameras" in tables
    assert "parking_slots" in tables
    assert "slot_occupancy_states" in tables
    assert "occupancy_events" in tables
    assert "event_feedback" in tables
