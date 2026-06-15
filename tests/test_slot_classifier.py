import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.config import settings
from app.models import Point, Polygon
from app.vision.frame_analyzer import FrameAnalyzer
from app.vision.occupancy import SlotState
from app.vision.pklot import slots_from_pklot_annotation
from app.vision.slot_classifier import FEATURE_COUNT, SlotClassifier, slot_features
from evaluation.offline_eval import Counts, evaluate
from evaluation.pklot_dataset import select_samples
from evaluation.train_slot_classifier import train


def manifest(tmp_path: Path) -> Path:
    """Small, fully local split with identical geometry and deliberately wrong folder dates."""
    rows = []
    for day in range(1, 6):
        directory = tmp_path / "PUCPR" / "Sunny" / "2012-09-16"
        directory.mkdir(parents=True, exist_ok=True)
        image = directory / f"2012-10-{day:02d}_06_00_00.jpg"
        frame = np.full((64, 128, 3), 140, dtype=np.uint8)
        frame[12:48, 76:112] = 10
        frame[22:40, 86:102] = 240
        assert cv2.imwrite(str(image), frame)
        xml = image.with_suffix(".xml")
        xml.write_text(
            """<parking>
            <space id="1" occupied="0"><contour><point x="0" y="0"/><point x="63" y="0"/>
              <point x="63" y="63"/><point x="0" y="63"/></contour></space>
            <space id="2" occupied="1"><contour><point x="64" y="0"/><point x="127" y="0"/>
              <point x="127" y="63"/><point x="64" y="63"/></contour></space>
            <space id="3"><contour><point x="34" y="0"/><point x="94" y="0"/>
              <point x="94" y="63"/><point x="34" y="63"/></contour></space>
            </parking>""",
            encoding="utf-8",
        )
        rows.append(
            json.dumps(
                {
                    "image_path": str(image),
                    "xml_path": str(xml),
                    "lot_id": "PUCPR",
                    "weather": "Sunny",
                    "capture_date": "2012-09-16",
                }
            )
        )
    path = tmp_path / "pklot.jsonl"
    path.write_text("\n".join(reversed(rows)), encoding="utf-8")
    return path


def test_split_uses_capture_days_and_rejects_duplicate_or_incomplete_data(tmp_path: Path) -> None:
    path = manifest(tmp_path)
    days = [
        [sample.day for sample in select_samples(path, split)]
        for split in ("train", "validation", "test")
    ]
    assert days == [["2012-10-01", "2012-10-02", "2012-10-03"], ["2012-10-04"], ["2012-10-05"]]
    assert select_samples(path, "train", 1)[0].day == "2012-10-02"
    record = path.read_text().splitlines()[0]
    path.write_text(record + "\n" + record)
    with pytest.raises(ValueError, match="duplicate"):
        select_samples(path, "train")
    path.write_text(record)
    with pytest.raises(ValueError, match="three capture days"):
        select_samples(path, "train")


def test_classifier_round_trip_and_label_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = manifest(tmp_path)
    training = select_samples(source, "train")
    path = tmp_path / "model.yml"
    # Enough rows to split the leaves in the tiny synthetic fixture.
    classifier = train(training * 20, path)
    monkeypatch.setattr(settings, "slot_classifier_path", str(path))
    analyzer = FrameAnalyzer.from_settings()
    with pytest.raises(ValueError, match="training days"):
        evaluate(training, analyzer)

    samples = select_samples(source, "test")
    frame, annotation = samples[0].read()
    slots = slots_from_pklot_annotation(annotation)
    indices, features = slot_features(frame, slots)
    assert indices == [0, 1, 2]
    assert features.shape == (3, FEATURE_COUNT)
    assert np.isfinite(features).all()
    assert features.dtype == np.float32
    first = analyzer.analyze(frame, slots)
    assert first.model_version == classifier.version
    assert first.scores[0].occupancy_score < 0.35
    assert first.scores[1].occupancy_score > 0.65
    assert first.scores[0].fusion_source == "slot_classifier"
    assert first.scores[0].observation().fusion_source == "slot_classifier"
    result = evaluate(samples, analyzer)
    assert result["metrics"]["occupancy_f1"] == 1.0
    assert result["metrics"]["unlabeled"] == 1

    # Flip every label in the XML without touching any image pixels.
    xml = samples[0].xml
    flipped = xml.read_text().replace('occupied="0"', 'occupied="x"')
    xml.write_text(
        flipped.replace('occupied="1"', 'occupied="0"').replace('occupied="x"', 'occupied="1"')
    )
    frame, annotation = samples[0].read()
    assert analyzer.analyze(frame, slots_from_pklot_annotation(annotation)) == first
    result = evaluate(samples, analyzer)
    assert result["metrics"]["occupancy_f1"] == 0.0
    assert result["by_camera_weather"]["PUCPR/Sunny"]["false_free_rate"] == 1.0

    for points in [
        [(0, 0), (0, 32), (32, 0)],
        [(-1, 0), (0, 32), (32, 32), (32, 0)],
        [(0, 0), (0, 32), (0, 32), (0, 0)],
    ]:
        slots[0].polygon = Polygon(points=[Point(x=x, y=y) for x, y in points])
        scores = analyzer.analyze(frame, slots).scores
        assert scores[0].quality_score == 0.0
        assert scores[0].occupancy_score == 0.5
        assert scores[1] == first.scores[1]


def test_incompatible_model_fails_loudly(tmp_path: Path) -> None:
    path = tmp_path / "bad.yml"
    with pytest.raises(ValueError, match="does not exist"):
        SlotClassifier.load(path)
    path.write_text("%YAML:1.0\n---\nfeatures: old\n")
    with pytest.raises(ValueError, match="Incompatible"):
        SlotClassifier.load(path)


def test_abstentions_reduce_recall_and_never_count_as_free() -> None:
    counts = Counts()
    assert counts.metrics()["occupancy_f1"] is None
    for truth, prediction in [
        (True, SlotState.occupied),
        (True, SlotState.maybe_free),
        (True, SlotState.free),
        (False, SlotState.unknown),
        (False, SlotState.occupied),
        (None, SlotState.free),
    ]:
        counts.add(truth, prediction)
    metrics = counts.metrics()
    assert metrics["labeled_slots"] == 5
    assert metrics["unlabeled"] == 1
    assert metrics["occupancy_precision"] == 0.5
    assert metrics["occupancy_recall"] == 1 / 3
    assert metrics["occupancy_f1"] == 2 / 5
    assert metrics["false_free_rate"] == 1 / 3
    assert metrics["false_occupied_rate"] == 0.5
    assert metrics["unknown_rate"] == 2 / 5


def test_gate_checks_fail_undefined_rates_and_report_group_errors() -> None:
    from evaluation.offline_eval import check_gates

    gates = {"occupancy_f1": 0.95, "false_free_rate": 0.02, "unknown_rate": 0.05}
    assert check_gates(Counts().metrics(), gates) == list(gates)
    assert check_gates(Counts(true_occupied=98, false_free=2).metrics(), gates) == []
    assert check_gates(Counts(true_occupied=97, false_free=3).metrics(), gates) == [
        "false_free_rate"
    ]


def test_holdout_excludes_every_day_of_a_camera(tmp_path: Path) -> None:
    path = manifest(tmp_path)
    content = path.read_text()
    path.write_text(content + "\n" + content.replace("PUCPR", "UFPR04"))
    training = select_samples(path, "train", holdout_lot="PUCPR")
    testing = select_samples(path, "test", holdout_lot="PUCPR")
    assert {sample.lot for sample in training} == {"UFPR04"}
    assert {sample.lot for sample in testing} == {"PUCPR"}
    with pytest.raises(ValueError, match="Unknown holdout"):
        select_samples(path, "test", holdout_lot="missing")


def test_configured_classifier_uses_pixels_in_the_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    from app.ai_models.yolov8 import DetectorRuntime, YOLOv8VehicleDetector
    from app.main import create_app
    from app.vision.pklot import layout_from_pklot_xml

    source = manifest(tmp_path)
    model = tmp_path / "forest.yml"
    classifier = train(select_samples(source, "train") * 20, model)
    sample = select_samples(source, "test")[0]
    layout = layout_from_pklot_xml(sample.xml)
    layout["labels"] = {"PUCPR-1": "occupied", "PUCPR-2": "free"}
    layout_path = tmp_path / "input.json"
    layout_path.write_text(json.dumps(layout), encoding="utf-8")
    monkeypatch.setattr(settings, "slot_classifier_path", str(model))
    monkeypatch.setattr(settings, "bootstrap_layout_path", str(layout_path))
    monkeypatch.setattr(settings, "auto_analyze_reference_on_startup", False)
    monkeypatch.setattr(settings, "processed_dir", str(tmp_path / "processed"))
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "uploads"))
    app = create_app(seed=True)
    app.state.context.vision.detector = YOLOv8VehicleDetector(
        DetectorRuntime(model_path=str(tmp_path / "missing.pt"))
    )
    with TestClient(app) as api:
        assert api.get("/system/pipeline").json()["model_version"] == classifier.version
        assert {s["state"] for s in api.get("/slots/states").json()} == {"unknown"}
        result = api.post(
            "/analysis/image",
            files={"file": (sample.image.name, sample.image.read_bytes(), "image/jpeg")},
        )
        assert result.status_code == 200
        states = {s["slot_id"]: s for s in result.json()["slot_states"]}
        assert states["PUCPR-1"]["state"] == "free"
        assert states["PUCPR-2"]["state"] == "occupied"
        assert states["PUCPR-2"]["model_version"] == classifier.version
        assert api.get(result.json()["overlay_uri"]).status_code == 200


def test_accuracy_and_recall_gates_cannot_be_met_by_abstaining() -> None:
    from evaluation.offline_eval import check_gates

    results = Counts(true_occupied=8, true_free=7, unknown_free=3, unknown_occupied=2)
    metrics = results.metrics()
    assert metrics["strict_accuracy"] == metrics["decision_coverage"] == 0.75
    assert metrics["occupancy_precision"] == 1.0
    assert metrics["occupancy_recall"] == 0.8
    assert check_gates(
        metrics,
        {
            "strict_accuracy": 0.9,
            "occupancy_precision": 0.99,
            "occupancy_recall": 0.9,
            "false_occupied_rate": 0.001,
        },
    ) == ["strict_accuracy", "occupancy_recall"]
    assert Counts().metrics()["strict_accuracy"] is None


@pytest.mark.parametrize("kind", ["cnn", "multiscale", "robust"])
def test_cnn_export_and_serving_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from app.vision.slot_classifier import CNN_VERSION, MULTISCALE_VERSION, ROBUST_VERSION, SlotCNN

    source = manifest(tmp_path)
    training = select_samples(source, "train")
    path = tmp_path / "slot-cnn.yml"
    model = train(training, path, model=kind, device="cpu")
    assert isinstance(model, SlotCNN)
    expected_version = {
        "cnn": CNN_VERSION,
        "multiscale": MULTISCALE_VERSION,
        "robust": ROBUST_VERSION,
    }[kind]
    assert model.version.startswith(f"{expected_version}:")
    assert (model.wide is not None) == (kind != "cnn")
    assert (model.occlusion is not None) == (kind == "robust")
    assert model.training_days == {sample.camera_day for sample in training}
    assert path.is_file()
    with pytest.raises(ValueError, match="already exists"):
        train(training, path, model=kind)
    monkeypatch.setattr(settings, "slot_classifier_path", str(path))
    analyzer = FrameAnalyzer.from_settings()
    with pytest.raises(ValueError, match="training days"):
        evaluate(training, analyzer)
    sample = select_samples(source, "test")[0]
    frame, annotation = sample.read()
    slots = slots_from_pklot_annotation(annotation)
    analysis = analyzer.analyze(frame, slots)
    assert analysis.model_version == model.version
    assert analysis.scores[1].quality_score > 0.35
    assert analysis.scores[1].fusion_source == "slot_classifier"

    # The same OpenCV Net services multiple request threads with different batch sizes.
    patches = np.random.default_rng(1).integers(0, 256, (17, 32, 32, 3), dtype=np.uint8)
    batches = [patches[:n] for n in (1, 9, 17, 2)] * 3
    expected = [model.close.logits(batch) for batch in batches]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for actual, serial in zip(pool.map(model.close.logits, batches), expected, strict=True):
            np.testing.assert_allclose(actual, serial, atol=1e-5)

    sample.xml.write_text(sample.xml.read_text().replace('occupied="1"', 'occupied="0"'))
    frame, annotation = sample.read()
    assert analyzer.analyze(frame, slots_from_pklot_annotation(annotation)) == analysis
    report = evaluate([sample], analyzer)
    assert report["by_camera_day"][sample.camera_day] == report["metrics"]
    assert report["metrics"]["unlabeled"] == 1


def test_occlusion_masks_hide_only_corners_and_preserve_target_center() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from evaluation.slot_cnn import _corner_masks

    masks = _corner_masks("cpu").numpy()
    assert masks.shape == (48, 1, 32, 32)
    assert masks.min() == 0 and masks.max() == 1
    assert not masks[:, :, 13:19, 13:19].any()
    assert np.all(masks.mean(axis=(1, 2, 3)) < 1 / 3)
    corners = masks[:, 0, (0, 0, -1, -1), (0, -1, -1, 0)]
    assert (corners.max(axis=1) == 1).all()
    assert not (corners[:, :2] * corners[:, 2:]).any()


def test_export_mismatch_in_second_view_does_not_publish_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from dataclasses import replace

    from evaluation import slot_cnn

    def export_mismatched_context(
        patches: np.ndarray, labels: np.ndarray, device: str, *, wide: bool = False
    ) -> slot_cnn.Export:
        artifact = slot_cnn._export(slot_cnn._network(wide=wide), patches)
        if wide:
            return replace(artifact, reference_logits=artifact.reference_logits + 1)
        return artifact

    monkeypatch.setattr(slot_cnn, "train_network", export_mismatched_context)
    output = tmp_path / "models" / "candidate.yml"
    with pytest.raises(ValueError, match="context classifier disagrees"):
        train(select_samples(manifest(tmp_path), "train"), output, model="multiscale")
    assert not list(output.parent.iterdir())


def test_paired_report_splits_corrected_deferred_and_new_errors(tmp_path: Path) -> None:
    from evaluation.offline_eval import ErrorChanges

    changes = ErrorChanges()
    for previous, current in [
        (SlotState.occupied, SlotState.free),
        (SlotState.occupied, SlotState.occupied),
        (SlotState.occupied, SlotState.maybe_free),
        (SlotState.occupied, SlotState.unknown),
        (SlotState.free, SlotState.occupied),
        (SlotState.maybe_occupied, SlotState.occupied),
        (SlotState.free, SlotState.unknown),
    ]:
        changes.add(previous, current, error=SlotState.occupied)
    assert changes == ErrorChanges(corrected=1, deferred=2, persistent=1, introduced=2)
    assert changes.relative_reduction() == 0.25
    assert ErrorChanges(corrected=99, persistent=1).relative_reduction() == 0.99
    assert ErrorChanges(persistent=1, introduced=1).relative_reduction() == -1.0

    source = manifest(tmp_path)
    model = train(select_samples(source, "train") * 20, tmp_path / "model.yml")
    samples = select_samples(source, "test")
    report = evaluate(samples, FrameAnalyzer(classifier=model), baseline=model)
    assert report["comparison"]["baseline_version"] == model.version
    assert report["comparison"]["baseline_metrics"] == report["metrics"]
    assert not any(report["comparison"]["false_occupied"].values())
    assert not any(report["comparison"]["false_free"].values())
    assert report["comparison"]["false_occupied_reduction"] is None
    with pytest.raises(ValueError, match="training days"):
        evaluate(select_samples(source, "train"), FrameAnalyzer(), baseline=model)
