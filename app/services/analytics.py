from __future__ import annotations

from datetime import datetime, timezone

from app.models import DwellSummary, OccupancyState, UtilizationSummary
from app.repository import ParkingRepository


class AnalyticsService:
    def __init__(self, repository: ParkingRepository) -> None:
        self.repository = repository

    def utilization(self, site_id: str | None = None) -> UtilizationSummary:
        snapshot = self.repository.slot_snapshot(site_id)
        counts = {state: 0 for state in OccupancyState}
        for _, occupancy in snapshot:
            counts[occupancy.state if occupancy else OccupancyState.unknown] += 1

        total = len(snapshot)
        occupied = counts[OccupancyState.occupied]
        return UtilizationSummary(
            site_id=site_id,
            total_slots=total,
            occupied_slots=occupied,
            free_slots=counts[OccupancyState.free],
            blocked_slots=counts[OccupancyState.blocked],
            reserved_slots=counts[OccupancyState.reserved],
            unknown_slots=counts[OccupancyState.unknown],
            utilization_rate=round(occupied / total, 4) if total else 0.0,
        )

    def dwell(self, site_id: str | None = None) -> list[DwellSummary]:
        now = datetime.now(timezone.utc)
        summaries: list[DwellSummary] = []
        for _, state in self.repository.slot_snapshot(site_id):
            if state is None:
                continue
            since = state.occupied_since if state.state == OccupancyState.occupied else None
            summaries.append(
                DwellSummary(
                    slot_id=state.slot_id,
                    state=state.state,
                    dwell_seconds=max(0.0, (now - since).total_seconds()) if since else 0.0,
                    since=since,
                )
            )
        return sorted(summaries, key=lambda summary: summary.slot_id)
