from dataclasses import dataclass
from datetime import datetime

from app.vision.occupancy import SlotState


@dataclass(frozen=True)
class ParkingEvent:
    id: str
    slot_id: str
    previous_state: SlotState
    next_state: SlotState
    confidence: float
    trace_id: str
    occurred_at: datetime
    evidence_uri: str | None = None
