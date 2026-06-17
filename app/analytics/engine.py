from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from math import isfinite

from app.models import (
    EntryExitSummary,
    HeatmapCell,
    HeatmapResponse,
    OccupancyPrediction,
    OccupancyState,
    ParkingEvent,
    ParkingSlot,
    SlotOccupancy,
    VehicleTrack,
)
from app.utils.geometry import polygon_centroid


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
        centers = ((track.camera_id, track.center_x, track.center_y) for track in tracks)
        return self._bin_centers(centers, site_id, cell_size)

    def occupancy_heatmap(
        self,
        snapshot: list[tuple[ParkingSlot, SlotOccupancy | None]],
        site_id: str | None = None,
        camera_id: str | None = None,
        cell_size: float = 80.0,
    ) -> HeatmapResponse:
        centers = []
        for slot, state in snapshot:
            if not slot.active or state is None or state.state != OccupancyState.occupied:
                continue
            if (site_id is not None and slot.site_id != site_id) or (
                camera_id is not None and state.camera_id != camera_id
            ):
                continue
            center = polygon_centroid(slot.polygon)
            if center is not None:
                centers.append((state.camera_id, center.x, center.y))
        return self._bin_centers(centers, site_id, cell_size)

    def _bin_centers(
        self,
        centers: Iterable[tuple[str, float, float]],
        site_id: str | None,
        cell_size: float,
    ) -> HeatmapResponse:
        if not isfinite(cell_size) or cell_size <= 0:
            raise ValueError("cell_size must be finite and positive.")
        buckets: dict[tuple[str, int, int], int] = defaultdict(int)
        for camera, x, y in centers:
            buckets[(camera, int(x // cell_size), int(y // cell_size))] += 1
        cells = [
            HeatmapCell(camera_id=camera, x=x * cell_size, y=y * cell_size, intensity=count)
            for (camera, x, y), count in sorted(buckets.items())
        ]
        return HeatmapResponse(site_id=site_id, cells=cells)

    def predict_occupancy(
        self,
        states: Sequence[SlotOccupancy | None],
        site_id: str | None,
        horizon_minutes: int,
    ) -> OccupancyPrediction:
        if not states:
            rate = 0.0
        else:
            rate = sum(
                1
                for state in states
                if state is not None and state.state == OccupancyState.occupied
            ) / len(states)
        return OccupancyPrediction(
            site_id=site_id,
            horizon_minutes=horizon_minutes,
            predicted_occupancy_rate=round(rate, 4),
            method="current-state-baseline",
        )
