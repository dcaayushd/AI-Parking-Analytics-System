from dataclasses import dataclass


@dataclass(frozen=True)
class ImagePoint:
    x: float
    y: float


@dataclass(frozen=True)
class WorldPoint:
    x: float
    y: float


@dataclass(frozen=True)
class Calibration:
    camera_id: str
    version: str
    image_points: tuple[ImagePoint, ...]
    world_points: tuple[WorldPoint, ...]

    def is_publishable(self) -> bool:
        return len(self.image_points) >= 4 and len(self.image_points) == len(self.world_points)
