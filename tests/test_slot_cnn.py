from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.models import ParkingSlot, Point, Polygon
from app.vision.frame_analyzer import FrameAnalyzer
from app.vision.slot_classifier import (
    CNN_VERSION,
    MULTISCALE_VERSION,
    SlotClassifier,
    SlotCNN,
    SlotNetwork,
)
from app.vision.slot_patches import SLOT_MARGIN, WIDE_MARGIN, corner_views, slot_patches


def _slot(x: int = 0) -> ParkingSlot:
    corners = [(10, 12), (57, 8), (54, 50), (14, 48)]
    return ParkingSlot(
        id=f"s{x}",
        site_id="site",
        zone_id="zone",
        layout_version="v1",
        polygon=Polygon(points=[Point(x=xx + x, y=y) for xx, y in corners]),
    )


def _classifier() -> SlotCNN:
    return SlotCNN("test", frozenset({"demo/2026-01-01"}), SlotNetwork(cv2.dnn.Net()), 1.0, 4.0)


@pytest.mark.parametrize("margin", [SLOT_MARGIN, WIDE_MARGIN])
def test_rotating_or_reversing_vertices_keeps_identical_cnn_inputs(margin: int) -> None:
    image = np.random.default_rng(3).integers(0, 256, (70, 130, 3), dtype=np.uint8)
    slot = _slot()
    points = slot.polygon.points
    slots = []
    for order in (points, points[::-1]):
        for start in range(4):
            polygon = Polygon(points=order[start:] + order[:start])
            slots.append(slot.model_copy(update={"polygon": polygon}))
    indices, patches = slot_patches(image, slots, margin=margin)
    assert indices == list(range(8))
    assert patches.shape == (8, 32, 32, 3)
    assert (patches == patches[0]).all()

    # Reusing a slot ID must not reuse an old homography or frame boundary.
    slot.polygon = _slot(65).polygon
    assert not np.array_equal(slot_patches(image, [slot], margin=margin)[1][0], patches[0])
    assert slot_patches(image[:, :100], [slot], margin=margin)[0] == []


def test_blank_invalid_and_nonfinite_slots_are_unknown_without_losing_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = np.random.default_rng(2).integers(0, 256, (70, 320, 3), dtype=np.uint8)
    image[:60, :64] = 0
    slots = [_slot(), _slot(-12), _slot(64), _slot(128), _slot(192), _slot(256)]

    def forward(self: SlotNetwork, batch: np.ndarray) -> np.ndarray:
        assert batch.shape == (4, 32, 32, 3)
        return np.array([-9.0, np.nan, np.inf, 9.0])

    monkeypatch.setattr(SlotNetwork, "logits", forward)
    analyzer = FrameAnalyzer(classifier=_classifier())
    analysis = analyzer.analyze(image, slots)
    assert analysis.quality.quality_score > 0.35
    for index in (0, 1, 3, 4):
        score = analysis.scores[index]
        assert score.occupancy_score == 0.5 and score.quality_score == 0
    assert analysis.scores[2].occupancy_score < 0.35
    assert analysis.scores[5].occupancy_score > 0.65
    assert analyzer.analyze(image, []).scores == []


def test_ambiguous_detections_are_checked_against_mirrored_views(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[np.ndarray] = []

    def forward(self: SlotNetwork, batch: np.ndarray) -> np.ndarray:
        calls.append(batch)
        if len(calls) == 1:
            return np.array([-8.0, 5.0, 9.0, 3.0])
        return np.array([-1.0, 6.0] * 3)

    monkeypatch.setattr(SlotNetwork, "logits", forward)
    image = np.random.default_rng(2).integers(0, 256, (70, 256, 3), dtype=np.uint8)
    slots = [_slot(i * 64) for i in range(4)]
    result = _classifier().predict(image, slots)
    assert len(calls) == 2
    assert calls[1].shape == (6, 32, 32, 3)
    for i, view in enumerate(((True, False), (False, True), (True, True))):
        rows, cols = (-1 if flip else 1 for flip in view)
        np.testing.assert_array_equal(calls[1][2 * i : 2 * i + 2], calls[0][[1, 3], ::rows, ::cols])
    assert result[0] is not None and result[0] < 0.35
    assert result[1] is not None and 0.35 < result[1] < 0.65
    assert result[2] is not None and result[2] > 0.65
    assert result[3] is not None and result[3] > 0.65


def test_wider_context_only_checks_uncertain_stalls_and_preserves_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = np.random.default_rng(5).integers(0, 256, (70, 384, 3), dtype=np.uint8)
    # This trapezoid has a perspective singularity only in the wider crop.
    trapezoid = _slot()
    trapezoid.polygon = Polygon(
        points=[Point(x=x, y=y) for x, y in [(30, 12), (40, 12), (60, 59), (4, 59)]]
    )
    slots = [trapezoid, _slot(-12), *[_slot(i * 64) for i in range(1, 6)]]
    wide = _classifier().close
    model = replace(_classifier(), wide=wide)
    calls: list[int] = []

    def forward(self: SlotNetwork, batch: np.ndarray) -> np.ndarray:
        calls.append(len(batch))
        if self is wide:
            _, expected = slot_patches(image, [slots[i] for i in (3, 4, 6)], margin=WIDE_MARGIN)
            np.testing.assert_array_equal(batch, expected)
            return np.array([9.0, -9.0, -9.0])
        if len(calls) == 1:
            return np.array([4.0, -9.0, 4.0, 2.0, 8.0, -2.0])
        return np.array([4.0, 4.0, 2.0, -2.0] * 3)

    monkeypatch.setattr(SlotNetwork, "logits", forward)
    scores = model.predict(image, slots)
    assert calls == [6, 12, 3]
    assert scores[0] is scores[1] is scores[4] is None
    assert scores[2] is not None and scores[2] < 0.35
    assert scores[3] == pytest.approx(1 / (1 + np.exp(-(6.0 - 1) / 4)))
    assert scores[5] is not None and scores[5] > 0.65
    assert scores[6] is not None and scores[6] < 0.35


def test_corner_views_preserve_center_orientation_and_input() -> None:
    original = np.random.default_rng(31).integers(0, 256, (2, 32, 32, 3), dtype=np.uint8)
    patches = original.copy()
    views = corner_views(patches).reshape(4, *patches.shape)
    np.testing.assert_array_equal(patches, original)
    for k, view in enumerate(views):
        np.testing.assert_array_equal(view[:, 14:18, 14:18], original[:, 14:18, 14:18])
        rotated = np.rot90(view, k, axes=(1, 2))
        source = np.rot90(original, k, axes=(1, 2))
        np.testing.assert_array_equal(rotated[:, 0, 0], source[:, 28, 28])
        np.testing.assert_array_equal(rotated[:, 16:, 16:], source[:, 16:, 16:])


@pytest.mark.parametrize("veto", [-5.0, np.nan, np.inf])
def test_robust_classifier_checks_only_uncertain_positives_and_abstains_on_conflict(
    monkeypatch: pytest.MonkeyPatch,
    veto: float,
) -> None:
    image = np.random.default_rng(4).integers(0, 256, (70, 384, 3), dtype=np.uint8)
    slots = [_slot(i * 64) for i in range(6)]
    model = replace(_classifier(), wide=_classifier().close, occlusion=_classifier().close)
    calls = []

    def review(
        self: SlotNetwork, patches: np.ndarray, center: float
    ) -> tuple[np.ndarray, np.ndarray]:
        calls.append(len(patches))
        assert center == 1.0
        if self is model.close:
            return np.array([9.0, 4.0, -2.0, 4.0, 4.0, -9.0]), np.arange(1, 5)
        assert self is model.wide
        return np.array([6.0, -3.0, -7.0, 9.0]), np.array([])

    def verify(self: SlotNetwork, batch: np.ndarray) -> np.ndarray:
        assert self is model.occlusion
        calls.append(len(batch))
        _, close = slot_patches(image, [slots[1], slots[4]], margin=SLOT_MARGIN)
        np.testing.assert_array_equal(batch, corner_views(close))
        return np.array([7.0, 8.0] * 3 + [7.0, veto])

    monkeypatch.setattr(SlotNetwork, "review", review)
    monkeypatch.setattr(SlotNetwork, "logits", verify)
    scores = model.predict(image, slots)
    assert calls == [6, 4, 8]
    assert scores[0] is not None and scores[0] > 0.65
    assert scores[1] == pytest.approx(1 / (1 + np.exp(-(4.8 - 1) / 4)))
    assert scores[2] is not None and scores[2] < 0.35
    assert scores[3] is scores[4] is None
    assert scores[5] is not None and scores[5] < 0.35


def test_large_layout_matches_independent_stalls_across_batch_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = np.random.default_rng(13).integers(0, 256, (70, 384, 3), dtype=np.uint8)
    image[:, 64:128] = 0
    slots = ([_slot(-12)] + [_slot(64 * i) for i in range(6)]) * 36
    model = replace(_classifier(), wide=_classifier().close)
    batch_sizes: list[int] = []

    def forward(self: SlotNetwork, batch: np.ndarray) -> np.ndarray:
        batch_sizes.append(len(batch))
        means = batch[:, 8:-8, 8:-8, 0].mean(axis=(1, 2))
        return np.asarray((means - 128.0) / 2.0)

    monkeypatch.setattr(SlotNetwork, "logits", forward)
    expected = [model.predict(image, [slot])[0] for slot in slots[:7]] * 36
    assert len(set(expected)) >= 3 and expected[0] is expected[2] is None
    batch_sizes.clear()
    assert model.predict(image, slots) == expected
    assert 64 in batch_sizes and max(batch_sizes) <= 3 * 64


def test_cnn_rejects_artifacts_without_decision_parameters_or_weights(tmp_path: Path) -> None:
    path = tmp_path / "bad.yml"
    path.write_text(
        f"%YAML:1.0\n---\nfeatures: {CNN_VERSION}\ntraining_days: [ test ]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="decision parameters"):
        SlotClassifier.load(path)
    path.write_text(path.read_text() + "logit_center: 1.0\nlogit_scale: 4.0\n")
    with pytest.raises(ValueError, match="Missing ONNX"):
        SlotClassifier.load(path)
    path.write_text(path.read_text().replace(CNN_VERSION, MULTISCALE_VERSION))
    with pytest.raises(ValueError, match="context_onnx"):
        SlotClassifier.load(path)
