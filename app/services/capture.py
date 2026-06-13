from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings
from app.models import CaptureStatus
from app.repository import ParkingRepository
from app.services.parking import ParkingService
from app.vision.video_processor import VideoProcessingConfig, VideoProcessor


class RealtimeCaptureManager:
    def __init__(self, repository: ParkingRepository, parking_service: ParkingService) -> None:
        self.repository = repository
        self.parking_service = parking_service
        self._threads: dict[str, threading.Thread] = {}
        self._stop_events: dict[str, threading.Event] = {}
        self._statuses: dict[str, CaptureStatus] = {}
        self._lock = threading.Lock()

    def start(
        self,
        camera_id: str,
        sample_every: int | None = None,
        max_frames: int | None = None,
    ) -> CaptureStatus:
        camera = self.repository.cameras.get(camera_id)
        if camera is None:
            raise ValueError(f"Unknown camera: {camera_id}")
        if not camera.stream_uri:
            raise ValueError(f"Camera has no stream URI: {camera_id}")

        existing = self._threads.get(camera_id)
        if existing is not None and existing.is_alive():
            return self.status(camera_id)

        stop_event = threading.Event()
        self._stop_events[camera_id] = stop_event
        now = datetime.now(timezone.utc)
        self._statuses[camera_id] = CaptureStatus(
            camera_id=camera_id,
            running=True,
            started_at=now,
            updated_at=now,
        )
        thread = threading.Thread(
            target=self._run_capture,
            args=(
                camera_id,
                camera.stream_uri,
                sample_every or settings.realtime_sample_every,
                max_frames,
            ),
            daemon=True,
        )
        self._threads[camera_id] = thread
        thread.start()
        return self.status(camera_id)

    def stop(self, camera_id: str) -> CaptureStatus:
        stop_event = self._stop_events.get(camera_id)
        if stop_event is not None:
            stop_event.set()
        thread = self._threads.get(camera_id)
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            status = self._statuses.get(camera_id)
            if status is None:
                status = CaptureStatus(camera_id=camera_id, running=False)
            else:
                status = status.model_copy(
                    update={"running": False, "updated_at": datetime.now(timezone.utc)}
                )
            self._statuses[camera_id] = status
            return status

    def status(self, camera_id: str) -> CaptureStatus:
        with self._lock:
            status = self._statuses.get(camera_id)
            if status is None:
                return CaptureStatus(camera_id=camera_id, running=False)
            thread = self._threads.get(camera_id)
            running = thread is not None and thread.is_alive() and status.running
            if running == status.running:
                return status
            status = status.model_copy(update={"running": running})
            self._statuses[camera_id] = status
            return status

    def statuses(self) -> list[CaptureStatus]:
        camera_ids = sorted(set(self.repository.cameras) | set(self._statuses))
        return [self.status(camera_id) for camera_id in camera_ids]

    def _run_capture(
        self,
        camera_id: str,
        stream_uri: str,
        sample_every: int,
        max_frames: int | None,
    ) -> None:
        stop_event = self._stop_events[camera_id]
        source = self._opencv_source(stream_uri)
        processor = VideoProcessor(self.parking_service)
        try:
            result = processor.process_stream(
                source=source,
                config=VideoProcessingConfig(
                    camera_id=camera_id,
                    sample_every=sample_every,
                    max_frames=max_frames,
                ),
                should_stop=stop_event.is_set,
            )
            self._set_status(
                camera_id,
                running=False,
                frames_read=result.frames_read,
                frames_processed=result.frames_processed,
                events_emitted=result.events_emitted,
                last_error=None,
            )
        except Exception as exc:  # noqa: BLE001
            self._set_status(camera_id, running=False, last_error=str(exc))

    def _set_status(self, camera_id: str, **updates: object) -> None:
        with self._lock:
            current = self._statuses.get(
                camera_id, CaptureStatus(camera_id=camera_id, running=False)
            )
            self._statuses[camera_id] = current.model_copy(
                update={**updates, "updated_at": datetime.now(timezone.utc)}
            )

    def _opencv_source(self, stream_uri: str) -> str:
        if stream_uri.startswith("file://"):
            return str(Path(stream_uri.removeprefix("file://")).expanduser())
        return stream_uri
