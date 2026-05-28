import numpy as np

from app.models import BoundingBox, ParkingSlot, Point, Polygon, VehicleDetection
from app.repository import ParkingRepository
from app.services.parking import ParkingService
from app.services.vision_pipeline import VisionPipeline
from app.vision.frame_analyzer import FrameAnalyzer, OccupancyFusionConfig


def slot(slot_id: str = "P-001", start: int = 0, end: int = 100) -> ParkingSlot:
    return ParkingSlot(
        id=slot_id,
        site_id="site-main",
        zone_id="main-lot",
        polygon=Polygon(
            points=[
                Point(x=start, y=start),
                Point(x=end, y=start),
                Point(x=end, y=end),
                Point(x=start, y=end),
            ]
        ),
        layout_version="layout-main-v1",
    )


def detection(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    confidence: float = 0.90,
    class_name: str = "car",
) -> VehicleDetection:
    return VehicleDetection(
        class_name=class_name,
        confidence=confidence,
        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
    )


def test_ai_occupancy_suppresses_shadow_false_positives() -> None:
    frame = np.full((100, 100, 3), 128, dtype=np.uint8)
    occupancy_mask = np.zeros((100, 100), dtype=np.uint8)
    occupancy_mask[10:60, 10:60] = 255
    parking_slot = slot("P-SHADOW")

    scores_no_yolo = FrameAnalyzer().score_slots(
        frame, occupancy_mask, [parking_slot], normalize=True, detections=None
    )
    assert scores_no_yolo[0].occupancy_score <= 0.25

    scores_with_yolo = FrameAnalyzer().score_slots(
        frame,
        occupancy_mask,
        [parking_slot],
        normalize=True,
        detections=[detection(200, 200, 300, 300)],
    )
    assert scores_with_yolo[0].occupancy_score <= 0.25
    assert scores_with_yolo[0].fusion_source == "ai_suppressed"


def test_ai_occupancy_detects_low_edge_vehicle() -> None:
    frame = np.full((100, 100, 3), 128, dtype=np.uint8)
    occupancy_mask = np.zeros((100, 100), dtype=np.uint8)
    parking_slot = slot("P-CAR", start=10, end=90)

    scores_no_yolo = FrameAnalyzer().score_slots(
        frame, occupancy_mask, [parking_slot], normalize=True, detections=None
    )
    assert scores_no_yolo[0].occupancy_score < 0.35

    scores_with_yolo = FrameAnalyzer().score_slots(
        frame,
        occupancy_mask,
        [parking_slot],
        normalize=True,
        detections=[detection(5, 5, 95, 95, confidence=0.85)],
    )
    assert scores_with_yolo[0].occupancy_score >= 0.95
    assert scores_with_yolo[0].fusion_source == "ai_occupied"
    assert scores_with_yolo[0].detection_overlap >= 0.95


def test_ai_occupancy_interpolates_marginal_overlap() -> None:
    frame = np.full((120, 120, 3), 128, dtype=np.uint8)
    occupancy_mask = np.zeros((120, 120), dtype=np.uint8)
    parking_slot = slot("P-MARGINAL", start=10, end=110)

    score = FrameAnalyzer().score_slots(
        frame,
        occupancy_mask,
        [parking_slot],
        normalize=True,
        detections=[detection(10, 10, 110, 30, confidence=0.90)],
    )[0]

    assert score.fusion_source == "ai_marginal"
    assert 0.25 < score.occupancy_score < 0.85


def test_ai_occupancy_ignores_low_confidence_detector_noise() -> None:
    frame = np.full((100, 100, 3), 128, dtype=np.uint8)
    occupancy_mask = np.full((100, 100), 255, dtype=np.uint8)
    parking_slot = slot("P-NOISE")

    score = FrameAnalyzer().score_slots(
        frame,
        occupancy_mask,
        [parking_slot],
        normalize=True,
        detections=[detection(0, 0, 100, 100, confidence=0.10)],
    )[0]

    assert score.occupancy_score <= 0.25
    assert score.fusion_source == "ai_suppressed"


def test_ai_occupancy_thresholds_are_settings_overridable() -> None:
    frame = np.full((100, 100, 3), 128, dtype=np.uint8)
    occupancy_mask = np.zeros((100, 100), dtype=np.uint8)
    parking_slot = slot("P-CONFIG")
    analyzer = FrameAnalyzer(
        OccupancyFusionConfig(
            occupied_overlap_threshold=0.20,
            free_overlap_threshold=0.05,
            no_detection_score_cap=0.25,
            occupied_score_floor=0.95,
            marginal_occupied_score_floor=0.85,
            detection_min_confidence=0.35,
            spillover_bbox_share_threshold=0.12,
        )
    )

    score = analyzer.score_slots(
        frame,
        occupancy_mask,
        [parking_slot],
        normalize=True,
        detections=[detection(0, 0, 100, 22, confidence=0.90)],
    )[0]

    assert score.occupancy_score >= 0.95
    assert score.fusion_source == "ai_occupied"


def test_ai_occupancy_caps_large_detector_spillover_without_slot_anchor() -> None:
    frame = np.full((600, 1000, 3), 128, dtype=np.uint8)
    occupancy_mask = np.zeros((600, 1000), dtype=np.uint8)
    parking_slot = slot("P-ANCHOR-SPILLOVER", start=20, end=120)

    score = FrameAnalyzer().score_slots(
        frame,
        occupancy_mask,
        [parking_slot],
        normalize=True,
        detections=[detection(0, 0, 999, 500, confidence=0.96)],
    )[0]

    assert score.fusion_source == "ai_occupied"
    assert score.detection_overlap >= 0.95
    assert score.occupancy_score < 0.65


def test_pipeline_falls_back_when_detector_only_loose_bbox_overlaps_slot() -> None:
    frame = np.full((160, 160, 3), 128, dtype=np.uint8)
    frame[54:108, 38:122] = 36
    frame[66:96, 58:102] = 72
    occupancy_mask = np.zeros((160, 160), dtype=np.uint8)
    parking_slot = slot("P-UNDERCOVER", start=20, end=140)
    repository = ParkingRepository()
    pipeline = VisionPipeline(repository, ParkingService(repository))

    assert pipeline._detector_under_covers_edge_occupied_slots(  # noqa: SLF001
        detections=[detection(20, 20, 140, 140, confidence=0.10)],
        frame=frame,
        occupancy_mask=occupancy_mask,
        slots=[parking_slot],
    )


def test_visual_fallback_rejects_line_and_shadow_only_evidence() -> None:
    frame = np.full((160, 160, 3), 128, dtype=np.uint8)
    parking_slot = slot("P-LINES", start=20, end=140)
    occupancy_mask = np.full((160, 160), 255, dtype=np.uint8)

    # Paint-like stripes and a dark shadow should not become a confident car.
    frame[24:28, 20:140] = 235
    frame[132:136, 20:140] = 235
    frame[20:140, 24:28] = 235
    frame[20:140, 132:136] = 235
    frame[72:88, 20:140] = 80

    score = FrameAnalyzer().score_slots(
        frame,
        occupancy_mask,
        [parking_slot],
        normalize=True,
        detections=None,
    )[0]

    assert score.occupancy_score <= 0.35


def test_visual_fallback_rejects_neighbor_vehicle_edge_spillover() -> None:
    frame = np.full((160, 160, 3), 128, dtype=np.uint8)
    parking_slot = slot("P-EDGE-SPILL", start=20, end=140)
    occupancy_mask = np.full((160, 160), 255, dtype=np.uint8)

    # A neighboring parked car crossing only the stall boundary should not
    # count as a centered vehicle in this stall.
    frame[20:62, 20:140] = 32
    frame[62:140, 20:140] = 128

    score = FrameAnalyzer().score_slots(
        frame,
        occupancy_mask,
        [parking_slot],
        normalize=True,
        detections=None,
    )[0]

    assert score.occupancy_score <= 0.35


def test_visual_fallback_marks_adjacent_vehicle_sandwich_as_uncertain() -> None:
    frame = np.full((160, 160, 3), 128, dtype=np.uint8)
    parking_slot = slot("P-EDGE-SANDWICH", start=20, end=140)
    occupancy_mask = np.full((160, 160), 255, dtype=np.uint8)

    frame[20:58, 20:140] = 32
    frame[102:140, 20:140] = 32
    frame[66:94, 20:140] = 128

    score = FrameAnalyzer().score_slots(
        frame,
        occupancy_mask,
        [parking_slot],
        normalize=True,
        detections=None,
    )[0]

    assert 0.35 < score.occupancy_score < 0.65


def test_visual_fallback_rejects_low_contrast_asphalt_patch() -> None:
    frame = np.full((160, 160, 3), 92, dtype=np.uint8)
    parking_slot = slot("P-ASPHALT", start=20, end=140)
    occupancy_mask = np.full((160, 160), 255, dtype=np.uint8)

    frame[58:90, 42:118] = 80

    score = FrameAnalyzer().score_slots(
        frame,
        occupancy_mask,
        [parking_slot],
        normalize=True,
        detections=None,
    )[0]

    assert score.occupancy_score <= 0.35


def test_visual_fallback_detects_centered_vehicle_body_without_yolo() -> None:
    frame = np.full((160, 160, 3), 128, dtype=np.uint8)
    parking_slot = slot("P-VISUAL", start=20, end=140)
    occupancy_mask = np.zeros((160, 160), dtype=np.uint8)

    frame[54:108, 38:122] = 36
    frame[66:96, 58:102] = 72

    score = FrameAnalyzer().score_slots(
        frame,
        occupancy_mask,
        [parking_slot],
        normalize=True,
        detections=None,
    )[0]

    assert score.occupancy_score >= 0.65


def test_visual_fallback_detects_partial_high_contrast_vehicle_body() -> None:
    frame = np.full((160, 160, 3), 96, dtype=np.uint8)
    parking_slot = slot("P-PARTIAL-CAR", start=20, end=140)
    occupancy_mask = np.zeros((160, 160), dtype=np.uint8)

    frame[36:128, 34:82] = 26
    frame[52:110, 52:100] = 68
    frame[68:98, 58:92] = 118

    score = FrameAnalyzer().score_slots(
        frame,
        occupancy_mask,
        [parking_slot],
        normalize=True,
        detections=None,
    )[0]

    assert score.occupancy_score >= 0.65


def test_visual_fallback_detects_bright_overhead_vehicle_roof() -> None:
    frame = np.full((160, 160, 3), 80, dtype=np.uint8)
    parking_slot = slot("P-BRIGHT-ROOF", start=20, end=140)
    occupancy_mask = np.zeros((160, 160), dtype=np.uint8)

    frame[56:104, 36:124] = 210
    frame[64:96, 54:106] = 235
    frame[50:110, 34:44] = 40

    score = FrameAnalyzer().score_slots(
        frame,
        occupancy_mask,
        [parking_slot],
        normalize=True,
        detections=None,
    )[0]

    assert score.occupancy_score >= 0.65


def test_visual_fallback_rejects_bright_empty_pavement() -> None:
    frame = np.full((160, 160, 3), 216, dtype=np.uint8)
    parking_slot = slot("P-BRIGHT-EMPTY", start=20, end=140)
    occupancy_mask = np.zeros((160, 160), dtype=np.uint8)

    frame[20:140, 48:52] = 232
    frame[20:140, 106:110] = 232

    score = FrameAnalyzer().score_slots(
        frame,
        occupancy_mask,
        [parking_slot],
        normalize=True,
        detections=None,
    )[0]

    assert score.occupancy_score <= 0.35


def test_visual_fallback_rejects_flat_tree_shadow() -> None:
    frame = np.full((160, 160, 3), 80, dtype=np.uint8)
    parking_slot = slot("P-TREE-SHADOW", start=20, end=140)
    occupancy_mask = np.full((160, 160), 255, dtype=np.uint8)

    frame[20:140, 20:140] = 52
    frame[30:140, 46:50] = 64
    frame[20:130, 88:92] = 43
    frame[72:76, 28:136] = 60

    score = FrameAnalyzer().score_slots(
        frame,
        occupancy_mask,
        [parking_slot],
        normalize=True,
        detections=None,
    )[0]

    assert score.occupancy_score <= 0.35


def test_visual_fallback_marks_dark_occlusion_uncertain_when_edges_are_silent() -> None:
    frame = np.full((160, 160, 3), 68, dtype=np.uint8)
    parking_slot = slot("P-OCCLUDED-DARK", start=20, end=140)
    occupancy_mask = np.zeros((160, 160), dtype=np.uint8)

    frame[36:120, 32:128] = 42
    frame[58:96, 50:110] = 56
    frame[84:118, 60:120] = 35

    score = FrameAnalyzer().score_slots(
        frame,
        occupancy_mask,
        [parking_slot],
        normalize=True,
        detections=None,
    )[0]

    assert 0.35 < score.occupancy_score < 0.65


def test_visual_fallback_rejects_neighbor_vehicle_spillover() -> None:
    frame = np.full((160, 160, 3), 110, dtype=np.uint8)
    parking_slot = slot("P-SPILLOVER", start=20, end=140)
    occupancy_mask = np.zeros((160, 160), dtype=np.uint8)

    # A neighboring car touches the stall edge, but the stall core is empty.
    frame[18:46, 34:126] = 30
    occupancy_mask[20:48, 34:126] = 255

    score = FrameAnalyzer().score_slots(
        frame,
        occupancy_mask,
        [parking_slot],
        normalize=True,
        detections=None,
    )[0]

    assert score.occupancy_score <= 0.35
