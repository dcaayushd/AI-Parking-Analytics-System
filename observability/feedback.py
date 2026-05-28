from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class FeedbackRecord:
    event_id: str
    reviewer_id: str
    accepted: bool
    correction: str | None
    created_at: datetime


class FeedbackStore:
    def __init__(self) -> None:
        self._records: list[FeedbackRecord] = []

    def add(
        self,
        event_id: str,
        reviewer_id: str,
        accepted: bool,
        correction: str | None = None,
    ) -> FeedbackRecord:
        record = FeedbackRecord(
            event_id=event_id,
            reviewer_id=reviewer_id,
            accepted=accepted,
            correction=correction,
            created_at=datetime.now(timezone.utc),
        )
        self._records.append(record)
        return record

    def list(self) -> list[FeedbackRecord]:
        return list(self._records)
