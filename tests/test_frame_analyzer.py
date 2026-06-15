import cv2
import numpy as np

from app.models import BoundingBox, ParkingSlot, Point, Polygon, VehicleDetection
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


def test_sloped_edges_work_in_both_directions() -> None:
    from app.utils.geometry import point_in_polygon

    points = [Point(x=5, y=0), Point(x=10, y=5), Point(x=5, y=10), Point(x=0, y=5)]
    for order in (points, points[::-1]):
        polygon = Polygon(points=order)
        for y in (2, 8):
            assert point_in_polygon(Point(x=5, y=y), polygon)
            assert not point_in_polygon(Point(x=2, y=y), polygon)
            assert not point_in_polygon(Point(x=8, y=y), polygon)


def test_cropped_overlap_matches_full_image_reference() -> None:
    analyzer = FrameAnalyzer()
    frame = np.zeros((90, 130, 3), dtype=np.uint8)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    rng = np.random.default_rng(13)
    for _ in range(100):
        points = cv2.convexHull(rng.integers(0, [130, 90], (7, 2), dtype=np.int32))[:, 0]
        slot = ParkingSlot(
            id="a",
            site_id="s",
            zone_id="z",
            layout_version="v1",
            polygon=Polygon(points=[Point(x=x, y=y) for x, y in points]),
        )
        x, y = rng.integers([-20, -20], [130, 90]).tolist()
        box = BoundingBox(x1=x, y1=y, x2=x + 40, y2=y + 50)
        detection = VehicleDetection(class_name="car", confidence=0.8, bbox=box)
        score = analyzer.score_slots(frame, mask, [slot], detections=[detection])[0]
        polygon = cv2.fillPoly(np.zeros_like(mask), [points], 255)
        rectangle = cv2.rectangle(np.zeros_like(mask), (x, y), (x + 40, y + 50), 255, -1)
        overlap = cv2.countNonZero(cv2.bitwise_and(polygon, rectangle))
        expected = overlap / cv2.countNonZero(polygon)
        if x == 129 or y == 89:
            expected = 0  # A one-pixel clipped box is discarded.
        assert score.detection_overlap == round(expected, 4)


def test_invalid_and_offscreen_geometry_never_produces_a_free_signal() -> None:
    analyzer = FrameAnalyzer()
    frame = np.random.default_rng(1).integers(0, 256, (100, 100, 3), dtype=np.uint8)
    for coords in [
        [(110, 10), (150, 10), (150, 70), (110, 70)],
        [(0, 0), (50, 50), (90, 90)],
        [(-100, 20), (5, 20), (5, 70), (-100, 70)],
    ]:
        slot = ParkingSlot(
            id="a",
            site_id="s",
            zone_id="z",
            layout_version="v1",
            polygon=Polygon(points=[Point(x=x, y=y) for x, y in coords]),
        )
        cases: list[list[VehicleDetection] | None] = [None, []]
        for detections in cases:
            score = analyzer.analyze(frame, [slot], detections).scores[0]
            assert score.quality_score == 0
            assert score.occupancy_score == 0.5


def test_quality_matches_double_precision_on_dark_blurred_and_high_contrast_frames() -> None:
    analyzer = FrameAnalyzer()
    rng = np.random.default_rng(11)
    noise = rng.integers(0, 256, (359, 641, 3), dtype=np.uint8)
    checkerboard = np.zeros_like(noise)
    checkerboard[::2, 1::2] = 255
    checkerboard[1::2, ::2] = 255
    for frame in [
        noise,
        noise // 25,
        np.zeros_like(noise),
        np.full_like(noise, 255),
        checkerboard,
        cv2.GaussianBlur(noise, (5, 5), 1.5),
    ]:
        quality = analyzer.quality(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        assert quality.blur_score == round(min(variance / 240, 1.0), 4)
        assert quality.brightness_score == round(1.0 - abs(gray.mean() / 255 - 0.5) * 1.4, 4)
