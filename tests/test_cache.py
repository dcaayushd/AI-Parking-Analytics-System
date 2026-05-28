from app.services.semantic_cache import SemanticCache


def test_semantic_cache_normalizes_query_text() -> None:
    cache = SemanticCache(ttl_seconds=60)
    cache.set(" Which slots are FREE? ", {"answer": "A1"})

    assert cache.get("which slots are free?") == {"answer": "A1"}
