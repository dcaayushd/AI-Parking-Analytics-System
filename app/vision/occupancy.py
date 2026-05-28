from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class SlotState(str, Enum):
    free = "free"
    maybe_occupied = "maybe_occupied"
    occupied = "occupied"
    maybe_free = "maybe_free"
    unknown = "unknown"


@dataclass
class SlotObservation:
    slot_id: str
    occupancy_score: float
    quality_score: float
    observed_at: datetime


@dataclass
class SlotStateRecord:
    slot_id: str
    state: SlotState
    updated_at: datetime
    confidence: float
    smoothed_score: float = 0.0
    occupied_streak: int = 0
    free_streak: int = 0
    unknown_streak: int = 0


class OccupancyEngine:
    def __init__(
        self,
        enter_threshold: float = 0.65,
        exit_threshold: float = 0.35,
        smoothing_alpha: float = 0.62,
        transition_frames: int = 2,
        strong_enter_threshold: float = 0.85,
        strong_exit_threshold: float = 0.15,
        unknown_quality_threshold: float = 0.35,
    ) -> None:
        self.enter_threshold = enter_threshold
        self.exit_threshold = exit_threshold
        self.smoothing_alpha = min(max(smoothing_alpha, 0.0), 1.0)
        self.transition_frames = max(1, transition_frames)
        self.strong_enter_threshold = strong_enter_threshold
        self.strong_exit_threshold = strong_exit_threshold
        self.unknown_quality_threshold = unknown_quality_threshold
        self._states: dict[str, SlotStateRecord] = {}

    def update(self, observation: SlotObservation) -> SlotStateRecord:
        previous = self._states.get(observation.slot_id)
        score = min(max(observation.occupancy_score, 0.0), 1.0)
        quality = min(max(observation.quality_score, 0.0), 1.0)
        smoothed_score = self._smoothed_score(previous, score)

        occupied_signal = score >= self.enter_threshold
        free_signal = score <= self.exit_threshold
        occupied_streak = self._streak(
            previous.occupied_streak if previous is not None else 0,
            occupied_signal,
        )
        free_streak = self._streak(previous.free_streak if previous is not None else 0, free_signal)
        unknown_streak = self._streak(
            previous.unknown_streak if previous is not None else 0,
            quality < self.unknown_quality_threshold,
        )

        if quality < self.unknown_quality_threshold:
            state = SlotState.unknown
        elif previous is None:
            state = self._state_from_score(score)
        elif previous.state in {SlotState.free, SlotState.maybe_free, SlotState.unknown}:
            state = self._entering_state(score, smoothed_score, occupied_streak)
        else:
            if score <= self.strong_exit_threshold:
                state = SlotState.free
            elif free_streak >= self.transition_frames:
                state = SlotState.free
            elif score >= self.enter_threshold or smoothed_score >= self.enter_threshold:
                state = SlotState.occupied
            else:
                state = SlotState.maybe_occupied

        record = SlotStateRecord(
            slot_id=observation.slot_id,
            state=state,
            updated_at=observation.observed_at,
            confidence=score,
            smoothed_score=smoothed_score,
            occupied_streak=occupied_streak,
            free_streak=free_streak,
            unknown_streak=unknown_streak,
        )
        self._states[observation.slot_id] = record
        return record

    def _state_from_score(self, occupancy_score: float) -> SlotState:
        if occupancy_score >= self.enter_threshold:
            return SlotState.occupied
        if occupancy_score <= self.exit_threshold:
            return SlotState.free
        return SlotState.maybe_free

    def _entering_state(
        self,
        score: float,
        smoothed_score: float,
        occupied_streak: int,
    ) -> SlotState:
        if score >= self.strong_enter_threshold:
            return SlotState.occupied
        if occupied_streak >= self.transition_frames:
            return SlotState.occupied
        if score <= self.exit_threshold and smoothed_score <= self.exit_threshold:
            return SlotState.free
        return SlotState.maybe_free

    def _smoothed_score(self, previous: SlotStateRecord | None, score: float) -> float:
        if previous is None:
            return score
        return self.smoothing_alpha * score + (1.0 - self.smoothing_alpha) * previous.smoothed_score

    def _streak(self, previous_streak: int, signal: bool) -> int:
        if not signal:
            return 0
        return previous_streak + 1
