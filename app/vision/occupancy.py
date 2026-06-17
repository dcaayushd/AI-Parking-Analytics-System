from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from math import isfinite

MIN_OBSERVATION_QUALITY = 0.35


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
    confirmation_stream_id: str | None = None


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
    confirmation_stream_id: str | None = None
    occupied_since: datetime | None = None


class OccupancyEngine:
    def __init__(
        self,
        enter_threshold: float = 0.65,
        exit_threshold: float = 0.35,
        smoothing_alpha: float = 0.62,
        transition_frames: int = 2,
        strong_enter_threshold: float = 0.85,
        strong_exit_threshold: float = 0.15,
        unknown_quality_threshold: float = MIN_OBSERVATION_QUALITY,
    ) -> None:
        if not 0 <= exit_threshold < enter_threshold <= 1:
            raise ValueError("Occupancy thresholds must satisfy 0 <= exit < enter <= 1")
        self.enter_threshold = enter_threshold
        self.exit_threshold = exit_threshold
        self.smoothing_alpha = min(max(smoothing_alpha, 0.0), 1.0)
        self.transition_frames = max(1, transition_frames)
        self.strong_enter_threshold = max(strong_enter_threshold, enter_threshold)
        self.strong_exit_threshold = min(strong_exit_threshold, exit_threshold)
        self.unknown_quality_threshold = unknown_quality_threshold
        self._states: dict[str, SlotStateRecord] = {}

    def reset(self, slot_id: str) -> None:
        self._states.pop(slot_id, None)

    def update(self, observation: SlotObservation) -> SlotStateRecord:
        previous = self._states.get(observation.slot_id)
        # The current stay survives uncertainty. Only a confirmed departure
        # or an explicit reset (such as recalibration) ends it.
        occupied_since = previous.occupied_since if previous else None
        # Two uploads, reconnects or unrelated still images cannot form one streak.
        if previous and previous.confirmation_stream_id != observation.confirmation_stream_id:
            previous = None
        score = min(max(observation.occupancy_score, 0.0), 1.0)
        quality = min(max(observation.quality_score, 0.0), 1.0)
        if (
            not isfinite(observation.occupancy_score)
            or not isfinite(observation.quality_score)
            or quality < self.unknown_quality_threshold
        ):
            # A blind camera provides no votes toward either transition. Discard
            # the smoothing history as well, so recovery starts with clean evidence.
            record = SlotStateRecord(
                slot_id=observation.slot_id,
                state=SlotState.unknown,
                updated_at=observation.observed_at,
                confidence=0.0,
                smoothed_score=0.5,
                unknown_streak=1 + (previous.unknown_streak if previous else 0),
                confirmation_stream_id=observation.confirmation_stream_id,
                occupied_since=occupied_since,
            )
            self._states[observation.slot_id] = record
            return record

        smoothed_score = self._smoothed_score(previous, score)

        occupied_signal = score >= self.enter_threshold
        free_signal = score <= self.exit_threshold
        occupied_streak = self._streak(
            previous.occupied_streak if previous is not None else 0,
            occupied_signal,
        )
        free_streak = self._streak(previous.free_streak if previous is not None else 0, free_signal)
        if (
            observation.confirmation_stream_id is not None
            and occupied_signal
            and occupied_streak < self.transition_frames
            and (previous is None or previous.state != SlotState.occupied)
        ):
            # A passing vehicle can fill a stall crop for a single video frame.
            state = SlotState.maybe_occupied
        elif (
            observation.confirmation_stream_id is not None
            and occupied_since is not None
            and free_signal
            and free_streak < self.transition_frames
        ):
            # A momentary occlusion must not end a confirmed stay.
            state = SlotState.maybe_free
        elif previous is None:
            state = self._state_from_score(score)
        elif occupied_signal:
            if (
                previous.state == SlotState.occupied
                or score >= self.strong_enter_threshold
                or occupied_streak >= self.transition_frames
            ):
                state = SlotState.occupied
            else:
                state = SlotState.maybe_free
        elif free_signal:
            if (
                previous.state == SlotState.free
                or score <= self.strong_exit_threshold
                or free_streak >= self.transition_frames
            ):
                state = SlotState.free
            else:
                state = SlotState.maybe_occupied
        else:
            # Smoothing can express a leaning, never override ambiguous current evidence.
            state = SlotState.maybe_occupied if smoothed_score >= 0.5 else SlotState.maybe_free

        if state == SlotState.occupied and occupied_since is None:
            occupied_since = observation.observed_at
        elif state == SlotState.free:
            occupied_since = None
        record = SlotStateRecord(
            slot_id=observation.slot_id,
            state=state,
            updated_at=observation.observed_at,
            confidence=score,
            smoothed_score=smoothed_score,
            occupied_streak=occupied_streak,
            free_streak=free_streak,
            confirmation_stream_id=observation.confirmation_stream_id,
            occupied_since=occupied_since,
        )
        self._states[observation.slot_id] = record
        return record

    def _state_from_score(self, occupancy_score: float) -> SlotState:
        if occupancy_score >= self.enter_threshold:
            return SlotState.occupied
        if occupancy_score <= self.exit_threshold:
            return SlotState.free
        return SlotState.maybe_free

    def _smoothed_score(self, previous: SlotStateRecord | None, score: float) -> float:
        if previous is None or previous.state == SlotState.unknown:
            return score
        return self.smoothing_alpha * score + (1.0 - self.smoothing_alpha) * previous.smoothed_score

    def _streak(self, previous_streak: int, signal: bool) -> int:
        if not signal:
            return 0
        return previous_streak + 1
