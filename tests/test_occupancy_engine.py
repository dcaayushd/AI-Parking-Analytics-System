from datetime import datetime, timezone

from app.vision.occupancy import OccupancyEngine, SlotObservation, SlotState


def observation(score: float, quality: float = 0.95) -> SlotObservation:
    return SlotObservation(
        slot_id="P-001",
        occupancy_score=score,
        quality_score=quality,
        observed_at=datetime.now(timezone.utc),
    )


def test_temporal_engine_keeps_strong_arrivals_immediate() -> None:
    engine = OccupancyEngine()

    state = engine.update(observation(0.91))

    assert state.state == SlotState.occupied
    assert state.occupied_streak == 1


def test_temporal_engine_debounces_moderate_departure() -> None:
    engine = OccupancyEngine()
    assert engine.update(observation(0.91)).state == SlotState.occupied

    first_free_signal = engine.update(observation(0.30))
    second_free_signal = engine.update(observation(0.30))

    assert first_free_signal.state == SlotState.maybe_occupied
    assert second_free_signal.state == SlotState.free


def test_temporal_engine_allows_clear_departure_immediately() -> None:
    engine = OccupancyEngine()
    assert engine.update(observation(0.91)).state == SlotState.occupied

    state = engine.update(observation(0.08))

    assert state.state == SlotState.free


def test_temporal_engine_marks_low_quality_unknown() -> None:
    engine = OccupancyEngine()

    state = engine.update(observation(0.91, quality=0.10))

    assert state.state == SlotState.unknown
    assert state.unknown_streak == 1
