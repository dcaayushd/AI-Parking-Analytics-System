from __future__ import annotations

from datetime import datetime, timezone

from app.models import DwellSummary, OccupancyState, UtilizationSummary
from app.repository import ParkingRepository


class AnalyticsService:
    def __init__(self, repository: ParkingRepository) -> None:
        self.repository = repository

    def utilization(self, site_id: str | None = None) -> UtilizationSummary:
        slots = [slot for slot in self.repository.slots.values() if slot.active]
        if site_id is not None:
            slots = [slot for slot in slots if slot.site_id == site_id]

        slot_ids = {slot.id for slot in slots}
        states = [
            state
            for state in self.repository.occupancy.values()
            if state.slot_id in slot_ids
        ]
        counts = {state: 0 for state in OccupancyState}
        for occupancy in states:
            counts[occupancy.state] += 1

        total = len(slots)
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
        active_slot_ids = {slot.id for slot in self.repository.slots.values() if slot.active}
        states = [
            state for state in self.repository.occupancy.values() if state.slot_id in active_slot_ids
        ]
        if site_id is not None:
            slot_ids = {
                slot.id
                for slot in self.repository.slots.values()
                if slot.active and slot.site_id == site_id
            }
            states = [state for state in states if state.slot_id in slot_ids]

        summaries: list[DwellSummary] = []
        for state in states:
            since = self._last_arrival_at(state.slot_id) if state.state == OccupancyState.occupied else None
            summaries.append(
                DwellSummary(
                    slot_id=state.slot_id,
                    state=state.state,
                    dwell_seconds=(now - since).total_seconds() if since else 0.0,
                    since=since,
                )
            )
        return sorted(summaries, key=lambda summary: summary.slot_id)

    def _last_arrival_at(self, slot_id: str) -> datetime | None:
        arrivals = [
            event.occurred_at
            for event in self.repository.events.values()
            if event.slot_id == slot_id and event.event_type == "arrival"
        ]
        return max(arrivals) if arrivals else None
