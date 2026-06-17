from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import create_app
from app.models import Camera, OccupancyState, ParkingSlot, Point, Polygon
from app.repository import ParkingRepository
from app.services import capture as capture_module
from app.services.capture import RealtimeCaptureManager
from app.services.parking import ParkingService
from app.vision.video_processor import VideoProcessingConfig, VideoProcessor

URI = "rtsp://operator:secret@example.invalid/live?token=private"


@pytest.fixture
def manager(monkeypatch: pytest.MonkeyPatch) -> RealtimeCaptureManager:
    monkeypatch.setattr(settings, "slot_classifier_path", None)
    monkeypatch.setattr(
        cv2.videoio_registry, "hasBackend", lambda backend: backend == cv2.CAP_FFMPEG
    )
    repository = ParkingRepository()
    repository.upsert_camera(Camera(id="cam", name="Camera", site_id="a", stream_uri=URI))
    repository.upsert_slot(
        ParkingSlot(
            id="bay",
            site_id="a",
            zone_id="row",
            layout_version="v1",
            polygon=Polygon(
                points=[Point(x=5, y=5), Point(x=50, y=5), Point(x=50, y=45), Point(x=5, y=45)]
            ),
        )
    )
    return RealtimeCaptureManager(repository, ParkingService(repository))


def processor_for(manager: RealtimeCaptureManager) -> VideoProcessor:
    detector = Mock(load_error=None, model_version="test")
    detector.detect_frame.return_value = []
    return VideoProcessor(manager.parking_service, detector=detector)


def test_concurrent_starts_and_timed_out_stop_never_duplicate_a_worker(
    manager: RealtimeCaptureManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocked, resume = Event(), Event()
    frame = np.random.default_rng(3).integers(0, 256, (80, 80, 3), dtype=np.uint8)

    def read() -> tuple[bool, np.ndarray]:
        blocked.set()
        assert resume.wait(5)
        return True, frame

    capture = Mock()
    capture.get.return_value = 20
    capture.read.side_effect = read
    factory = Mock(return_value=processor_for(manager))
    monkeypatch.setattr(capture_module, "VideoProcessor", factory)
    monkeypatch.setattr(capture_module, "STOP_TIMEOUT_SECONDS", 0.0, raising=False)
    monkeypatch.setattr(cv2, "VideoCapture", Mock(return_value=capture))
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: manager.start("cam", 1, 1), range(24)))
        assert blocked.wait(2)
        assert len({result.started_at for result in results}) == 1
        assert factory.call_count == 1
        status = manager.stop("cam")
        assert status.running and status.stopping
        assert manager.start("cam", 1, 1).stopping
        assert factory.call_count == 1
    finally:
        resume.set()
        manager._threads["cam"].join(3)
    status = manager.status("cam")
    assert not status.running and not status.stopping and status.last_error is None
    assert manager.parking_service.list_states() == []
    capture.release.assert_called_once()
    manager.start("cam", 1, 1)
    manager._threads["cam"].join(3)
    assert manager.status("cam").frames_processed == 1
    assert factory.call_count == 2


def test_failed_stream_preserves_progress_and_marks_camera_down(
    manager: RealtimeCaptureManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = np.random.default_rng(3).integers(0, 256, (80, 80, 3), dtype=np.uint8)
    paused, resume = Event(), Event()
    capture = Mock()
    capture.get.return_value = 30

    def read() -> tuple[bool, np.ndarray | None]:
        if capture.read.call_count == 1:
            return True, frame
        paused.set()
        assert resume.wait(5)
        return False, None

    capture.read.side_effect = read
    monkeypatch.setattr(cv2, "VideoCapture", Mock(return_value=capture))
    monkeypatch.setattr(capture_module, "VideoProcessor", Mock(return_value=processor_for(manager)))
    manager.start("cam", 1)
    try:
        assert paused.wait(2)
        status = manager.status("cam")
        assert status.running
        assert status.frames_processed == status.frames_read == 1
        last = manager.repository.camera_health["cam"].last_frame_at
        assert last is not None
    finally:
        resume.set()
        manager._threads["cam"].join(3)
    status = manager.status("cam")
    assert not status.running and status.frames_processed == 1
    assert status.last_error and "disconnected" in status.last_error.lower()
    health = manager.repository.camera_health["cam"]
    assert health.status == "down" and health.frame_rate == 0
    assert health.last_frame_at == last
    assert manager.parking_service.list_states()[0].state == OccupancyState.unknown
    assert manager.parking_service.list_events() == []
    capture.release.assert_called_once()


def test_setup_failure_hides_credentials_and_allows_restart(
    manager: RealtimeCaptureManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = Mock(side_effect=RuntimeError(f"Could not read {URI}"))
    monkeypatch.setattr(capture_module, "VideoProcessor", factory)
    manager.start("cam")
    manager._threads["cam"].join(2)
    status = manager.status("cam")
    assert status.last_error and "RuntimeError" in status.last_error
    assert "secret" not in status.model_dump_json()
    assert "private" not in manager.repository.camera_health["cam"].model_dump_json()
    assert not status.running
    manager.start("cam")
    manager._threads["cam"].join(2)
    assert factory.call_count == 2


def test_disabled_and_unknown_cameras_cannot_create_workers_or_phantom_statuses() -> None:
    app = create_app(seed=False)
    api = TestClient(app)
    camera = {"id": "a", "name": "test", "site_id": "site", "enabled": False, "stream_uri": URI}
    created = api.post("/cameras", json=camera)
    assert created.status_code == 201
    for response in [created, api.get("/cameras"), api.get("/cameras/a")]:
        assert "secret" not in response.text and "private" not in response.text
    assert api.post("/capture/start", json={"camera_id": "a"}).status_code == 400
    assert api.post("/capture/missing/stop").status_code == 404
    assert [status["camera_id"] for status in api.get("/capture").json()] == ["a"]
    assert app.state.context.repository.cameras["a"].stream_uri == URI


@pytest.mark.parametrize("opened", [False, True])
def test_open_or_decode_failure_is_safe_and_always_releases_the_source(
    manager: RealtimeCaptureManager, monkeypatch: pytest.MonkeyPatch, opened: bool
) -> None:
    capture = Mock()
    capture.isOpened.return_value = opened
    capture.get.return_value = 30.0
    capture.read.return_value = (False, None)
    monkeypatch.setattr(cv2, "VideoCapture", Mock(return_value=capture))
    with pytest.raises(ValueError) as failure:
        processor_for(manager).process_stream(URI, VideoProcessingConfig("cam"))
    assert "secret" not in str(failure.value)
    capture.release.assert_called_once()


def test_stop_during_inference_discards_results_and_applies_io_timeouts(
    manager: RealtimeCaptureManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = np.random.default_rng(4).integers(0, 256, (80, 80, 3), dtype=np.uint8)
    reader = Mock()
    reader.get.return_value = 12.0
    reader.read.return_value = (True, frame)
    open_capture = Mock(return_value=reader)
    monkeypatch.setattr(cv2, "VideoCapture", open_capture)
    monkeypatch.setattr(settings, "realtime_max_startup_seconds", 3.5)
    stop = Event()
    processor = processor_for(manager)
    analyze = processor.analyzer.analyze

    def stop_after_analysis(*args: object, **kwargs: object) -> object:
        result = analyze(*args, **kwargs)  # type: ignore[arg-type]
        stop.set()
        return result

    monkeypatch.setattr(processor.analyzer, "analyze", stop_after_analysis)
    summary = processor.process_stream(
        URI, VideoProcessingConfig("cam", sample_every=1, max_frames=1), should_stop=stop.is_set
    )
    open_capture.assert_called_once_with(
        URI,
        cv2.CAP_FFMPEG,
        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3500, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3500],
    )
    assert summary.frames_read == 1 and summary.frames_processed == 0
    assert manager.parking_service.list_states() == []
    assert manager.parking_service.event_snapshot() == []
    reader.release.assert_called_once()


@pytest.mark.parametrize("backend", [cv2.CAP_FFMPEG, cv2.CAP_GSTREAMER, None])
def test_authenticated_urls_never_reach_file_backend_autodetection(
    manager: RealtimeCaptureManager, monkeypatch: pytest.MonkeyPatch, backend: int | None
) -> None:
    monkeypatch.setattr(cv2.videoio_registry, "hasBackend", lambda value: value == backend)
    reader = Mock()
    reader.isOpened.return_value = False
    open_capture = Mock(return_value=reader)
    monkeypatch.setattr(cv2, "VideoCapture", open_capture)
    with pytest.raises(ValueError) as failure:
        processor_for(manager).process_stream(
            "https://example.invalid/stream?token=private", VideoProcessingConfig("cam")
        )
    assert "private" not in str(failure.value)
    if backend is None:
        open_capture.assert_not_called()
    else:
        assert open_capture.call_count == 1
        assert open_capture.call_args.args[1] == backend
        reader.release.assert_called_once()


def test_camera_response_can_be_edited_without_clearing_a_write_only_uri() -> None:
    app = create_app(seed=False)
    api = TestClient(app)
    created = api.post(
        "/cameras", json={"id": "cam", "name": "East", "site_id": "a", "stream_uri": URI}
    ).json()
    assert "stream_uri" not in created
    assert api.post("/cameras", json={**created, "name": "West"}).status_code == 201
    assert app.state.context.repository.cameras["cam"].stream_uri == URI
    assert api.post("/cameras", json={**created, "stream_uri": None}).status_code == 201
    assert app.state.context.repository.cameras["cam"].stream_uri is None
