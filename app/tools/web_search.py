class WebSearchTool:
    """Placeholder for a guarded external search tool."""

    def search(self, query: str) -> list[dict[str, str]]:
        raise RuntimeError(
            "Web search is not enabled. Wire an approved provider before using this tool."
        )
