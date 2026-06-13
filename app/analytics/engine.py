from __future__ import annotations

from collections import defaultdict

from app.models import (
    EntryExitSummary,
    HeatmapCell,
    HeatmapResponse,
    OccupancyPrediction,
    ParkingEvent,
    SlotOccupancy,
    VehicleTrack,
)


class ParkingAnalyticsEngine:
    def entry_exit_summary(
        self,
        events: list[ParkingEvent],
        camera_id: str | None = None,
    ) -> EntryExitSummary:
        entries = exits = 0
        for event in events:
            if camera_id is not None and event.camera_id != camera_id:
                continue
            if event.event_type == "arrival":
                entries += 1
            elif event.event_type == "departure":
                exits += 1
        return EntryExitSummary(
            camera_id=camera_id, entries=entries, exits=exits, net_count=entries - exits
        )

    def heatmap(
        self,
        tracks: list[VehicleTrack],
        site_id: str | None = None,
        cell_size: float = 80.0,
    ) -> HeatmapResponse:
        buckets: dict[tuple[int, int], int] = defaultdict(int)
        for track in tracks:
            buckets[(int(track.center_x // cell_size), int(track.center_y // cell_size))] += 1
        cells = [
            HeatmapCell(x=x * cell_size, y=y * cell_size, intensity=float(count))
            for (x, y), count in sorted(buckets.items())
        ]
        return HeatmapResponse(site_id=site_id, cells=cells)

    def predict_occupancy(
        self,
        states: list[SlotOccupancy],
        site_id: str | None,
        horizon_minutes: int,
    ) -> OccupancyPrediction:
        if not states:
            rate = 0.0
        else:
            rate = sum(1 for state in states if state.state.value == "occupied") / len(states)
        return OccupancyPrediction(
            site_id=site_id,
            horizon_minutes=horizon_minutes,
            predicted_occupancy_rate=round(rate, 4),
            method="current-state-baseline",
        )
