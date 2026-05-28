from app.components.hybrid_retriever import SearchResult, tokenize


class Reranker:
    """Deterministic reranker for early development and testability."""

    def rerank(self, query: str, results: list[SearchResult], top_k: int = 5) -> list[SearchResult]:
        query_terms = set(tokenize(query))

        def score(result: SearchResult) -> float:
            title_bonus = 0.0
            metadata = result.document.metadata or {}
            title = metadata.get("title", "")
            if query_terms & set(tokenize(title)):
                title_bonus = 0.25
            evidence_bonus = 0.1 if metadata.get("evidence_uri") else 0.0
            return result.score + title_bonus + evidence_bonus

        return sorted(results, key=score, reverse=True)[:top_k]
