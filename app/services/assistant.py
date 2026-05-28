from __future__ import annotations

from uuid import uuid4

from app.components.hybrid_retriever import SearchDocument
from app.models import AssistantQueryRequest, AssistantQueryResponse
from app.repository import ParkingRepository
from app.security.input_guard import InputGuard
from app.security.output_filter import OutputFilter
from app.services.analytics import AnalyticsService
from app.services.rag_pipeline import RagPipeline


class AssistantService:
    def __init__(
        self,
        repository: ParkingRepository,
        analytics: AnalyticsService,
        pipeline: RagPipeline | None = None,
        input_guard: InputGuard | None = None,
        output_filter: OutputFilter | None = None,
    ) -> None:
        self.repository = repository
        self.analytics = analytics
        self.pipeline = pipeline or RagPipeline()
        self.input_guard = input_guard or InputGuard()
        self.output_filter = output_filter or OutputFilter()
        self._load_reference_documents()

    def answer(self, request: AssistantQueryRequest) -> AssistantQueryResponse:
        trace_id = f"trace-{uuid4().hex}"
        guard = self.input_guard.validate(request.query)
        if not guard.allowed:
            return AssistantQueryResponse(
                answer=guard.reason,
                route="security",
                sources=[],
                cached=False,
                guard_reason=guard.reason,
                trace_id=trace_id,
            )

        rag_answer = self.pipeline.answer(request.query)
        if rag_answer.route.name == "vision":
            answer, sources = self._vision_answer(request.site_id)
            cached = False
        elif rag_answer.route.name == "analytics":
            answer, sources = self._analytics_answer(request.site_id)
            cached = False
        else:
            answer = rag_answer.answer
            sources = rag_answer.sources
            cached = rag_answer.cached

        return AssistantQueryResponse(
            answer=self.output_filter.redact(answer),
            route=rag_answer.route.name,
            sources=sources,
            cached=cached,
            guard_reason=guard.reason,
            trace_id=trace_id,
        )

    def _vision_answer(self, site_id: str | None) -> tuple[str, list[str]]:
        slot_ids = {
            slot.id
            for slot in self.repository.slots.values()
            if site_id is None or slot.site_id == site_id
        }
        states = [
            state
            for state in self.repository.occupancy.values()
            if state.slot_id in slot_ids
        ]
        counts: dict[str, int] = {}
        for state in states:
            counts[state.state.value] = counts.get(state.state.value, 0) + 1
        answer = (
            f"Live parking state: {counts.get('occupied', 0)} occupied, "
            f"{counts.get('free', 0)} free, {counts.get('unknown', 0)} unknown "
            f"across {len(states)} tracked slots."
        )
        return answer, ["live-slot-state"]

    def _analytics_answer(self, site_id: str | None) -> tuple[str, list[str]]:
        utilization = self.analytics.utilization(site_id=site_id)
        answer = (
            f"Current utilization is {utilization.utilization_rate:.1%}: "
            f"{utilization.occupied_slots}/{utilization.total_slots} slots occupied, "
            f"{utilization.unknown_slots} unknown."
        )
        return answer, ["analytics-utilization"]

    def _load_reference_documents(self) -> None:
        self.pipeline.add_documents(
            [
                SearchDocument(
                    id="architecture",
                    text=(
                        "The parking analytics system ingests cameras, checks frame quality, "
                        "detects vehicles, tracks them, maps them to calibrated slots, and emits "
                        "auditable occupancy events."
                    ),
                    metadata={"title": "Architecture"},
                ),
                SearchDocument(
                    id="operations-runbook",
                    text=(
                        "When camera quality is degraded, the system should return unknown states "
                        "instead of confident free or occupied decisions."
                    ),
                    metadata={"title": "Operations Runbook"},
                ),
                SearchDocument(
                    id="evaluation-plan",
                    text=(
                        "Golden dataset evaluation tracks occupancy F1, false-free rate, event "
                        "latency, dwell time error, and camera degradation behavior."
                    ),
                    metadata={"title": "Evaluation Plan"},
                ),
            ]
        )
