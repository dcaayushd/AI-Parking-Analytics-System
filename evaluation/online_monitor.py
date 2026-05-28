from dataclasses import dataclass


@dataclass(frozen=True)
class OnlineHealthSnapshot:
    camera_id: str
    frame_rate: float
    unknown_state_rate: float
    p95_latency_ms: float


class OnlineMonitor:
    def classify(self, snapshot: OnlineHealthSnapshot) -> str:
        if snapshot.frame_rate <= 0:
            return "down"
        if snapshot.unknown_state_rate > 0.35 or snapshot.p95_latency_ms > 2000:
            return "degraded"
        return "ok"
