import cv2
import numpy as np

from app.models import ParkingSlot, Point, Polygon
from app.vision.frame_analyzer import FrameAnalyzer


def test_frame_analyzer_scores_slot_foreground() -> None:
    frame = np.full((100, 100, 3), 128, dtype=np.uint8)
    cv2.line(frame, (0, 0), (99, 99), (255, 255, 255), 2)
    foreground = np.zeros((100, 100), dtype=np.uint8)
    foreground[10:60, 10:60] = 255
    slot = ParkingSlot(
        id="A-001",
        site_id="site-main",
        zone_id="north-row",
        polygon=Polygon(
            points=[
                Point(x=0, y=0),
                Point(x=100, y=0),
                Point(x=100, y=100),
                Point(x=0, y=100),
            ]
        ),
        layout_version="layout-main-v1",
    )

    score = FrameAnalyzer().score_slots(frame, foreground, [slot])[0]

    assert score.slot_id == "A-001"
    assert 0.20 <= score.occupancy_score <= 0.30
    assert score.quality_score > 0
