from app.vision.space_detector import ImprovedSpaceDetector


def test_space_detector_does_not_merge_adjacent_slots() -> None:
    detector = ImprovedSpaceDetector()

    assert not detector._bboxes_overlap((0, 0, 100, 50), (100, 0, 200, 50))
    assert not detector._bboxes_overlap((0, 0, 100, 50), (92, 0, 192, 50))


def test_space_detector_merges_only_near_duplicate_boxes() -> None:
    detector = ImprovedSpaceDetector()

    assert detector._bboxes_overlap((0, 0, 100, 50), (2, 1, 98, 49))


def test_space_detector_accepts_vertical_space_aspect_ratio() -> None:
    detector = ImprovedSpaceDetector()

    candidates = [
        {"bbox": (10, 10, 35, 130), "area": 3000},
        {"bbox": (60, 10, 180, 35), "area": 3000},
    ]
    merged = detector._merge_overlapping_spaces(candidates)

    assert len(merged) == 2
