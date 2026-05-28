from app.components.hybrid_retriever import HybridRetriever, SearchDocument


def test_hybrid_retriever_returns_matching_documents() -> None:
    retriever = HybridRetriever(
        [
            SearchDocument(id="doc-1", text="Camera A has occupied parking slots."),
            SearchDocument(id="doc-2", text="Deployment runbook for Redis."),
        ]
    )

    results = retriever.search("occupied slot")

    assert results
    assert results[0].document.id == "doc-1"
    assert "occupied" in results[0].matched_terms
