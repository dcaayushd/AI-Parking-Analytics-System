class QueryRewriter:
    """Normalizes operator language before routing and retrieval."""

    SYNONYMS = {
        "parking spot": "parking slot",
        "bay": "slot",
        "empty": "free",
        "taken": "occupied",
        "overstay": "dwell violation",
    }

    def rewrite(self, query: str) -> str:
        normalized = " ".join(query.strip().split())
        lowered = normalized.lower()
        for source, target in self.SYNONYMS.items():
            lowered = lowered.replace(source, target)
        return lowered
