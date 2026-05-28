from app.services.query_router import QueryRoute, QueryRouter


class AdaptiveRouter:
    """Router facade where online success metrics can later influence routing."""

    def __init__(self, router: QueryRouter | None = None) -> None:
        self.router = router or QueryRouter()
        self._route_success: dict[str, int] = {}

    def route(self, query: str) -> QueryRoute:
        return self.router.route(query)

    def record_success(self, route_name: str) -> None:
        self._route_success[route_name] = self._route_success.get(route_name, 0) + 1

    def success_counts(self) -> dict[str, int]:
        return dict(self._route_success)
