import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.ai_models.yolov8 import YOLOv8VehicleDetector

from app.config import settings
from app.models import BoundingBox, OccupancyState, ParkingSlot, VehicleDetection
from app.repository import ParkingRepository
from app.services.parking import ParkingService
from app.services.vision_pipeline import VisionPipeline
from app.vision.pklot import (
    layout_from_pklot_xml,
    observations_from_pklot_annotation,
    parse_pklot_xml,
    slots_from_pklot_annotation,
)


class FakeUnderCoveringDetector(YOLOv8VehicleDetector):
    @property
    def model_version(self) -> str:
        return "fake-under-covering-detector"

    def detect_image(self, image_path: Path) -> tuple[np.ndarray, list[VehicleDetection]]:
        frame = cv2.imread(str(image_path))
        assert frame is not None
        return frame, [
            VehicleDetection(
                class_name="car",
                confidence=0.9,
                bbox=BoundingBox(x1=1.0, y1=1.0, x2=5.0, y2=5.0),
            )
        ]


def write_pklot_xml(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<parking>
  <space id="1" occupied="0">
    <contour>
      <point x="10" y="20" />
      <point x="50" y="20" />
      <point x="50" y="90" />
      <point x="10" y="90" />
    </contour>
  </space>
  <space id="2" occupied="1">
    <rotatedRect>
      <center x="90" y="60" />
      <size w="40" h="70" />
      <angle d="0" />
    </rotatedRect>
  </space>
</parking>
""",
        encoding="utf-8",
    )


def slot_center(slot: ParkingSlot) -> tuple[float, float]:
    points = slot.polygon.points
    return (
        sum(point.x for point in points) / len(points),
        sum(point.y for point in points) / len(points),
    )


def test_parse_pklot_xml_as_slots_and_labels(tmp_path: Path) -> None:
    xml_path = tmp_path / "PKLot" / "PKLot" / "PUCPR" / "Cloudy" / "2012-09-12" / "frame.xml"
    write_pklot_xml(xml_path)

    annotation = parse_pklot_xml(xml_path)
    slots = slots_from_pklot_annotation(annotation)
    observations = observations_from_pklot_annotation(annotation)

    assert annotation.lot_id == "PUCPR"
    assert annotation.weather == "Cloudy"
    assert annotation.capture_date == "2012-09-12"
    assert annotation.occupied_count == 1
    assert annotation.free_count == 1
    assert len(slots) == 2
    assert slots[0].id == "PUCPR-1"
    assert slots[0].site_id == "pklot-pucpr"
    assert len(observations) == 2
    assert observations[0].slot_id == "PUCPR-1"
    assert observations[0].occupancy_score == 0.05
    assert observations[1].occupancy_score == 0.95


def test_layout_from_pklot_xml_includes_camera_slots_and_labels(tmp_path: Path) -> None:
    xml_path = tmp_path / "PKLot" / "PKLot" / "UFPR04" / "Sunny" / "2013-01-01" / "frame.xml"
    write_pklot_xml(xml_path)

    layout = layout_from_pklot_xml(xml_path)

    assert layout["camera"]["id"] == "pklot-ufpr04-camera"
    assert layout["camera"]["site_id"] == "pklot-ufpr04"
    assert len(layout["slots"]) == 2
    assert layout["labels"]["UFPR04-1"] == "free"
    assert layout["labels"]["UFPR04-2"] == "occupied"


def test_repository_bootstraps_pklot_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "app_env", "local")
    monkeypatch.setattr(settings, "slot_classifier_path", None)
    xml_path = tmp_path / "PKLot" / "PKLot" / "UFPR04" / "Sunny" / "2013-01-01" / "frame.xml"
    write_pklot_xml(xml_path)
    layout_path = tmp_path / "layout.json"
    layout_path.write_text(
        json.dumps(layout_from_pklot_xml(xml_path)) + "\n",
        encoding="utf-8",
    )

    repository = ParkingRepository()
    repository.load_layout_file(layout_path)

    assert repository.occupancy["UFPR04-1"].state == OccupancyState.free
    assert repository.occupancy["UFPR04-2"].state == OccupancyState.occupied


def test_repository_augments_pucpr_visible_layout() -> None:
    repository = ParkingRepository()
    repository.load_layout_file(Path("data/index_config/pklot-sample-layout.json"))

    augmented_slots = [
        slot for slot in repository.slots.values() if slot.id.startswith("PUCPR-AUG-")
    ]

    assert len(augmented_slots) >= 111
    assert any(min(point.y for point in slot.polygon.points) < 80 for slot in augmented_slots)
    assert any(slot_center(slot)[1] > 620 for slot in augmented_slots)
    assert any(
        990 <= slot_center(slot)[0] <= 1090 and slot_center(slot)[1] < 70
        for slot in augmented_slots
    )
    assert any(
        990 <= slot_center(slot)[0] <= 1030 and 70 <= slot_center(slot)[1] <= 120
        for slot in augmented_slots
    )
    assert any(
        slot_center(slot)[0] >= 1160 and 220 <= slot_center(slot)[1] <= 350
        for slot in augmented_slots
    )
    assert any(
        slot_center(slot)[0] >= 1150 and slot_center(slot)[1] >= 490 for slot in augmented_slots
    )
    assert any(max(point.x for point in slot.polygon.points) < 240 for slot in augmented_slots)
    assert all(slot.layout_version.endswith("+visible-v5") for slot in augmented_slots)
    assert not any(
        slot_center(slot)[1] < 70 and slot_center(slot)[0] > 1095 for slot in augmented_slots
    )
    assert not any(
        80 <= slot_center(slot)[1] <= 145 and slot_center(slot)[0] >= 1040
        for slot in augmented_slots
    )
    assert not any(
        160 <= slot_center(slot)[1] <= 230 and slot_center(slot)[0] >= 1060
        for slot in augmented_slots
    )
    assert not any(
        240 <= slot_center(slot)[1] <= 390 and 1080 <= slot_center(slot)[0] < 1160
        for slot in augmented_slots
    )
    assert not any(
        250 <= slot_center(slot)[1] < 490 and 1120 <= slot_center(slot)[0] < 1160
        for slot in augmented_slots
    )
    assert not any(
        slot_center(slot)[1] >= 620 and 1010 <= slot_center(slot)[0] < 1150
        for slot in augmented_slots
    )
    assert all(slot.id in repository.occupancy for slot in augmented_slots)
    assert {repository.occupancy[slot.id].state for slot in augmented_slots} == {
        OccupancyState.unknown
    }


def test_vision_pipeline_only_replays_pklot_labels_when_requested(
    tmp_path: Path,
) -> None:
    xml_path = tmp_path / "PKLot" / "PKLot" / "UFPR04" / "Sunny" / "2013-01-01" / "frame.xml"
    image_path = xml_path.with_suffix(".jpg")
    write_pklot_xml(xml_path)
    assert cv2.imwrite(str(image_path), np.full((120, 140, 3), 180, dtype=np.uint8))

    layout_path = tmp_path / "layout.json"
    layout_path.write_text(json.dumps(layout_from_pklot_xml(xml_path)) + "\n", encoding="utf-8")
    repository = ParkingRepository()
    repository.load_layout_file(layout_path)
    pipeline = VisionPipeline(
        repository,
        ParkingService(repository),
        detector=FakeUnderCoveringDetector(),
    )

    inferred = pipeline.analyze_image(image_path, camera_id="pklot-ufpr04-camera")
    assert all(state.state == OccupancyState.unknown for state in inferred.slot_states)
    assert all(state.trace_id == inferred.trace_id for state in inferred.slot_states)
    assert all("pklot-xml" not in state.model_version for state in inferred.slot_states)

    response = pipeline.analyze_image(
        image_path, camera_id="pklot-ufpr04-camera", replay_pklot=True
    )
    states = {state.slot_id: state.state for state in response.slot_states}

    assert states == {
        "UFPR04-1": OccupancyState.free,
        "UFPR04-2": OccupancyState.occupied,
    }
    assert all(state.model_version == "pklot-xml:frame.xml" for state in response.slot_states)


def test_pklot_xml_analysis_keeps_augmented_visible_slots(tmp_path: Path) -> None:
    # Reproduce the sample layout without downloading the original dataset.
    image_path = tmp_path / "PUCPR" / "Sunny" / "2012-09-11" / "frame.jpg"
    write_pklot_xml(image_path.with_suffix(".xml"))
    assert cv2.imwrite(str(image_path), np.full((720, 1280, 3), 128, dtype=np.uint8))
    repository = ParkingRepository()
    repository.load_layout_file(Path("data/index_config/pklot-sample-layout.json"))
    pipeline = VisionPipeline(
        repository,
        ParkingService(repository),
        detector=FakeUnderCoveringDetector(),
    )

    response = pipeline.analyze_image(image_path, camera_id="pklot-pucpr-camera", replay_pklot=True)
    state_ids = {state.slot_id for state in response.slot_states}

    assert len(response.slot_states) > 100
    assert "PUCPR-1" in state_ids
    assert "PUCPR-AUG-001" in state_ids
    assert response.overlay_uri is not None
    assert "visible-layout-vision-v5" in response.slot_states[0].model_version


def test_uploaded_image_never_looks_up_labels_by_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from app.main import create_app

    xml_path = tmp_path / "PUCPR" / "Sunny" / "2012-09-11" / "frame.xml"
    write_pklot_xml(xml_path)
    monkeypatch.setattr(settings, "pklot_dataset_dir", str(tmp_path))
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "uploads"))
    monkeypatch.setattr(settings, "auto_analyze_reference_on_startup", False)
    app = create_app(seed=True)
    app.state.context.vision.detector = FakeUnderCoveringDetector()
    ok, image = cv2.imencode(".jpg", np.full((720, 1280, 3), 180, dtype=np.uint8))
    assert ok
    response = TestClient(app).post(
        "/analysis/image", files={"file": ("frame.jpg", image.tobytes(), "image/jpeg")}
    )
    assert response.status_code == 200
    states = response.json()["slot_states"]
    assert len(states) > 100
    assert all(state["state"] == "unknown" for state in states)
    assert all("pklot-xml" not in state["model_version"] for state in states)
