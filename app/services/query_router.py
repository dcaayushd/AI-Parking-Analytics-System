from dataclasses import dataclass
from typing import Literal

RouteName = Literal["vision", "analytics", "rag", "code", "web", "security"]


@dataclass(frozen=True)
class QueryRoute:
    name: RouteName
    confidence: float
    reason: str


class QueryRouter:
    def route(self, query: str) -> QueryRoute:
        normalized = query.lower()
        if any(term in normalized for term in ["slot", "camera", "occupied", "vehicle", "frame"]):
            return QueryRoute("vision", 0.8, "Query references parking vision state.")
        if any(term in normalized for term in ["utilization", "dwell", "forecast", "trend"]):
            return QueryRoute("analytics", 0.8, "Query references historical metrics.")
        if any(term in normalized for term in ["code", "function", "class", "module"]):
            return QueryRoute("code", 0.75, "Query references source code.")
        if any(term in normalized for term in ["internet", "latest", "external"]):
            return QueryRoute("web", 0.65, "Query requests external information.")
        if any(term in normalized for term in ["secret", "token", "private", "redact"]):
            return QueryRoute("security", 0.9, "Query references sensitive data handling.")
        return QueryRoute("rag", 0.55, "Default route for documentation and runbook retrieval.")
