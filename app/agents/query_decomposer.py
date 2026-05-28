class QueryDecomposer:
    def decompose(self, query: str) -> list[str]:
        separators = [" and ", ";", " then "]
        parts = [query]
        for separator in separators:
            next_parts: list[str] = []
            for part in parts:
                next_parts.extend(piece.strip() for piece in part.split(separator) if piece.strip())
            parts = next_parts
        return parts or [query]
