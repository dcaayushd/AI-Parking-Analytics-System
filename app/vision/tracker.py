from dataclasses import dataclass, field
from datetime import datetime

from app.vision.detectors import Detection


@dataclass
class Track:
    id: str
    detections: list[Detection] = field(default_factory=list)

    @property
    def last_seen_at(self) -> datetime | None:
        if not self.detections:
            return None
        return self.detections[-1].observed_at

    def add(self, detection: Detection) -> None:
        self.detections.append(detection)


class TrackStore:
    def __init__(self) -> None:
        self._tracks: dict[str, Track] = {}

    def upsert(self, track_id: str, detection: Detection) -> Track:
        track = self._tracks.setdefault(track_id, Track(id=track_id))
        track.add(detection)
        return track

    def get(self, track_id: str) -> Track | None:
        return self._tracks.get(track_id)
