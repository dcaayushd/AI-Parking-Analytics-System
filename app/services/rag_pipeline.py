from dataclasses import dataclass

from app.components.hybrid_retriever import HybridRetriever, SearchDocument
from app.components.reranker import Reranker
from app.services.query_rewriter import QueryRewriter
from app.services.query_router import QueryRoute, QueryRouter
from app.services.semantic_cache import SemanticCache


@dataclass(frozen=True)
class RagAnswer:
    answer: str
    route: QueryRoute
    sources: list[str]
    cached: bool = False


class RagPipeline:
    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        reranker: Reranker | None = None,
        cache: SemanticCache | None = None,
        router: QueryRouter | None = None,
        rewriter: QueryRewriter | None = None,
    ) -> None:
        self.retriever = retriever or HybridRetriever()
        self.reranker = reranker or Reranker()
        self.cache = cache or SemanticCache()
        self.router = router or QueryRouter()
        self.rewriter = rewriter or QueryRewriter()

    def add_documents(self, documents: list[SearchDocument]) -> None:
        self.retriever.add_documents(documents)

    def answer(self, query: str) -> RagAnswer:
        cached = self.cache.get(query)
        if cached is not None:
            return RagAnswer(
                answer=cached["answer"],
                route=cached["route"],
                sources=cached["sources"],
                cached=True,
            )

        rewritten = self.rewriter.rewrite(query)
        route = self.router.route(rewritten)
        results = self.reranker.rerank(rewritten, self.retriever.search(rewritten))
        sources = [result.document.id for result in results]
        if results:
            answer = "Relevant sources found: " + ", ".join(sources)
        else:
            answer = "No indexed source matched the query."

        payload = {"answer": answer, "route": route, "sources": sources}
        self.cache.set(query, payload)
        return RagAnswer(answer=answer, route=route, sources=sources)
