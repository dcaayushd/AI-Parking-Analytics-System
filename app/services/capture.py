from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app.config import settings
from app.models import CaptureStatus
from app.repository import ParkingRepository
from app.services.parking import ParkingService
from app.vision.video_processor import (
    VideoProcessingConfig,
    VideoProcessingResult,
    VideoProcessor,
    VideoStreamError,
)

STOP_TIMEOUT_SECONDS = 2.0


class RealtimeCaptureManager:
    def __init__(self, repository: ParkingRepository, parking_service: ParkingService) -> None:
        self.repository = repository
        self.parking_service = parking_service
        self._threads: dict[str, threading.Thread] = {}
        self._stop_events: dict[str, threading.Event] = {}
        self._statuses: dict[str, CaptureStatus] = {}
        self._lock = repository.lock

    def start(
        self,
        camera_id: str,
        sample_every: int | None = None,
        max_frames: int | None = None,
    ) -> CaptureStatus:
        with self._lock:
            camera = self.repository.cameras.get(camera_id)
            if camera is None:
                raise ValueError(f"Unknown camera: {camera_id}")
            if not camera.enabled:
                raise ValueError(f"Disabled camera: {camera_id}")
            if not camera.stream_uri:
                raise ValueError(f"Camera has no stream URI: {camera_id}")
            existing = self._threads.get(camera_id)
            if existing is not None and existing.is_alive():
                return self.status(camera_id)

            config = VideoProcessingConfig(
                camera_id=camera_id,
                sample_every=settings.realtime_sample_every
                if sample_every is None
                else sample_every,
                max_frames=max_frames,
                trace_id=f"capture-{uuid4().hex}",
            )
            stop_event = threading.Event()
            thread = threading.Thread(
                target=self._run_capture,
                args=(config, camera.stream_uri, stop_event),
                name=f"capture-{camera_id}",
                daemon=True,
            )
            now = datetime.now(timezone.utc)
            self._statuses[camera_id] = CaptureStatus(
                camera_id=camera_id, running=True, started_at=now, updated_at=now
            )
            self._stop_events[camera_id] = stop_event
            self._threads[camera_id] = thread
            try:
                thread.start()
            except RuntimeError:
                self._set_status(camera_id, running=False, last_error="Could not start capture.")
                raise
            return self.status(camera_id)

    def stop(self, camera_id: str) -> CaptureStatus:
        with self._lock:
            if camera_id not in self.repository.cameras:
                raise ValueError(f"Unknown camera: {camera_id}")
            thread = self._threads.get(camera_id)
            if thread is None or not thread.is_alive():
                return self.status(camera_id)
            self._stop_events[camera_id].set()
            if self._statuses[camera_id].running:
                self._set_status(camera_id, stopping=True)
        # The worker must be able to publish progress and finish while we wait.
        thread.join(timeout=STOP_TIMEOUT_SECONDS)
        return self.status(camera_id)

    def status(self, camera_id: str) -> CaptureStatus:
        with self._lock:
            status = self._statuses.get(camera_id)
            if status is None:
                return CaptureStatus(camera_id=camera_id, running=False)
            return status.model_copy()

    def statuses(self) -> list[CaptureStatus]:
        with self._lock:
            return [self.status(camera_id) for camera_id in sorted(self.repository.cameras)]

    def _run_capture(
        self, config: VideoProcessingConfig, stream_uri: str, stop_event: threading.Event
    ) -> None:
        camera_id = config.camera_id

        def cancelled() -> bool:
            camera = self.repository.cameras.get(camera_id)
            return (
                stop_event.is_set()
                or camera is None
                or not camera.enabled
                or camera.stream_uri != stream_uri
            )

        def progress(result: VideoProcessingResult) -> None:
            self._set_status(
                camera_id,
                frames_read=result.frames_read,
                frames_processed=result.frames_processed,
                events_emitted=result.events_emitted,
            )

        error = None
        try:
            if cancelled():
                return
            source = self._opencv_source(stream_uri)
            processor = VideoProcessor(self.parking_service)
            result = processor.process_stream(
                source=source, config=config, should_stop=cancelled, on_progress=progress
            )
            progress(result)
        except Exception as exc:
            # Third-party errors can contain a complete RTSP URL, including credentials.
            if not cancelled():
                error = (
                    str(exc)
                    if isinstance(exc, VideoStreamError)
                    else f"Capture failed ({type(exc).__name__})."
                )
        finally:
            with self._lock:
                if error and not cancelled():
                    self.parking_service.mark_capture_failed(camera_id, config.trace_id, error)
                self._set_status(camera_id, running=False, stopping=False, last_error=error)

    def _set_status(self, camera_id: str, **updates: object) -> None:
        with self._lock:
            self._statuses[camera_id] = self._statuses[camera_id].model_copy(
                update={**updates, "updated_at": datetime.now(timezone.utc)}
            )

    def _opencv_source(self, stream_uri: str) -> str:
        if stream_uri.startswith("file://"):
            return str(Path(stream_uri.removeprefix("file://")).expanduser())
        return stream_uri
