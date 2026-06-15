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


def test_degraded_frames_never_vote_for_recovery() -> None:
    for previous, signal, expected in [
        (0.05, 0.72, SlotState.occupied),
        (0.95, 0.30, SlotState.free),
    ]:
        engine = OccupancyEngine()
        engine.update(observation(previous))
        for _ in range(3):
            degraded = engine.update(observation(signal, quality=0.10))
            assert degraded.state == SlotState.unknown
            assert degraded.occupied_streak == degraded.free_streak == 0
        assert degraded.unknown_streak == 3
        first = engine.update(observation(signal))
        assert first.state not in (SlotState.free, SlotState.occupied)
        assert first.smoothed_score == signal
        assert engine.update(observation(signal)).state == expected


def test_ambiguous_score_cannot_inherit_confidence() -> None:
    engine = OccupancyEngine()
    engine.update(observation(1.0))
    assert engine.update(observation(0.59)).state == SlotState.maybe_occupied
    for invalid in (float("nan"), float("inf"), float("-inf")):
        assert engine.update(observation(invalid)).state == SlotState.unknown
        assert engine.update(observation(1.0, quality=invalid)).state == SlotState.unknown


def test_confirmed_video_occupancy_needs_consecutive_usable_samples() -> None:
    engine = OccupancyEngine()
    strong = observation(0.99)
    strong.confirmation_stream_id = "first"
    assert engine.update(strong).state == SlotState.maybe_occupied
    assert engine.update(observation(1, quality=0.2)).state == SlotState.unknown
    assert engine.update(strong).state == SlotState.maybe_occupied
    strong.confirmation_stream_id = "second"
    assert engine.update(strong).state == SlotState.maybe_occupied
    assert engine.update(strong).state == SlotState.occupied
    assert engine.update(strong).state == SlotState.occupied
    assert engine.update(observation(0.01)).state == SlotState.free
