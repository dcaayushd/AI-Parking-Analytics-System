from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from app.models import OccupancyState, ParkingSlot, SlotOccupancy, VehicleDetection


StateStyle = tuple[tuple[int, int, int], tuple[int, int, int], str]


STATE_STYLES: dict[OccupancyState, StateStyle] = {
    OccupancyState.free: ((79, 145, 20), (243, 253, 236), "FREE"),
    OccupancyState.occupied: ((43, 53, 192), (240, 241, 255), "OCCUPIED"),
    OccupancyState.unknown: ((0, 122, 196), (223, 247, 255), "UNKNOWN"),
    OccupancyState.blocked: ((107, 96, 86), (243, 240, 238), "BLOCKED"),
    OccupancyState.reserved: ((179, 102, 47), (255, 245, 238), "RESERVED"),
    OccupancyState.maintenance: ((193, 90, 114), (255, 239, 244), "SERVICE"),
}
DEFAULT_STYLE: StateStyle = STATE_STYLES[OccupancyState.unknown]


class ParkingOverlayRenderer:
    """Render production inspection overlays on original camera frames."""

    def render(
        self,
        frame: np.ndarray,
        slots: Sequence[ParkingSlot],
        states_by_slot: Mapping[str, SlotOccupancy],
        detections: Sequence[VehicleDetection] | None = None,
    ) -> np.ndarray:
        output = frame.copy()
        fill_layer = output.copy()

        for slot in slots:
            state = states_by_slot.get(slot.id)
            occupancy_state = state.state if state is not None else OccupancyState.unknown
            _, fill_color, _ = STATE_STYLES.get(occupancy_state, DEFAULT_STYLE)
            cv2.fillPoly(fill_layer, [self._display_polygon(slot)], fill_color)

        output = cv2.addWeighted(fill_layer, 0.14, output, 0.86, 0)

        for slot in slots:
            state = states_by_slot.get(slot.id)
            occupancy_state = state.state if state is not None else OccupancyState.unknown
            line_color, _, label = STATE_STYLES.get(occupancy_state, DEFAULT_STYLE)
            polygon = self._display_polygon(slot)
            cv2.polylines(output, [polygon], isClosed=True, color=line_color, thickness=2)
            self._draw_slot_label(output, slot, label, line_color)

        for detection in detections or []:
            self._draw_detection(output, detection)

        return output

    def _polygon(self, slot: ParkingSlot) -> np.ndarray:
        points = [(round(point.x), round(point.y)) for point in slot.polygon.points]
        return np.array(points, dtype=np.int32)

    def _display_polygon(self, slot: ParkingSlot) -> np.ndarray:
        polygon = self._polygon(slot).astype(np.float32)
        centroid = polygon.mean(axis=0)
        inset_pixels = 0.0
        inset_points = []
        for point in polygon:
            vector = centroid - point
            distance = float(np.linalg.norm(vector))
            if distance <= 0:
                inset_points.append(point)
                continue
            inset_points.append(point + vector * min(inset_pixels / distance, 0.35))
        return np.array(inset_points, dtype=np.int32)

    def _draw_slot_label(
        self,
        frame: np.ndarray,
        slot: ParkingSlot,
        label: str,
        color: tuple[int, int, int],
    ) -> None:
        x, y, width, height = cv2.boundingRect(self._display_polygon(slot))
        state_text = "UNK" if label == "UNKNOWN" else "OCC" if label == "OCCUPIED" else label
        lines = [state_text]
        scale = max(0.25, min(width / 220.0, height / 74.0, 0.38))
        thickness = 1
        line_metrics = [
            cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
            for line in lines
        ]
        line_height = max(metric[1] for metric in line_metrics) + 3
        block_height = line_height * len(lines)
        start_y = int(y + (height - block_height) / 2 + line_height - 2)
        for index, line in enumerate(lines):
            text_width = line_metrics[index][0]
            origin_x = max(x + int((width - text_width) / 2), 0)
            origin_y = min(max(start_y + index * line_height, 10), frame.shape[0] - 2)
            self._put_readable_text(frame, line, (origin_x, origin_y), scale, thickness, color)

    def _put_readable_text(
        self,
        frame: np.ndarray,
        text: str,
        origin: tuple[int, int],
        scale: float,
        thickness: int,
        color: tuple[int, int, int],
    ) -> None:
        cv2.putText(
            frame,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (20, 24, 31),
            thickness + 3,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            thickness + 1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    def _draw_detection(self, frame: np.ndarray, detection: VehicleDetection) -> None:
        x1 = round(detection.bbox.x1)
        y1 = round(detection.bbox.y1)
        x2 = round(detection.bbox.x2)
        y2 = round(detection.bbox.y2)
        color = (32, 90, 214)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{detection.class_name} {detection.confidence:.0%}"
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2,
            cv2.LINE_AA,
        )
