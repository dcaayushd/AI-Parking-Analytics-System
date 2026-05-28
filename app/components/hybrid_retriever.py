from dataclasses import dataclass
from math import log
from re import findall


@dataclass(frozen=True)
class SearchDocument:
    id: str
    text: str
    metadata: dict[str, str] | None = None


@dataclass(frozen=True)
class SearchResult:
    document: SearchDocument
    score: float
    matched_terms: tuple[str, ...]


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in findall(r"[a-zA-Z0-9_]+", text)]


class HybridRetriever:
    """Small dependency-free retriever used until a real vector store is wired in."""

    def __init__(self, documents: list[SearchDocument] | None = None) -> None:
        self.documents = documents or []

    def add_documents(self, documents: list[SearchDocument]) -> None:
        self.documents.extend(documents)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        query_terms = set(tokenize(query))
        if not query_terms:
            return []

        total_docs = max(len(self.documents), 1)
        doc_freq = {
            term: sum(1 for doc in self.documents if term in set(tokenize(doc.text)))
            for term in query_terms
        }

        results: list[SearchResult] = []
        for document in self.documents:
            tokens = tokenize(document.text)
            token_set = set(tokens)
            matched = tuple(sorted(query_terms & token_set))
            if not matched:
                continue
            score = 0.0
            for term in matched:
                tf = tokens.count(term) / max(len(tokens), 1)
                idf = log((1 + total_docs) / (1 + doc_freq[term])) + 1
                score += tf * idf
            results.append(SearchResult(document=document, score=score, matched_terms=matched))

        return sorted(results, key=lambda result: result.score, reverse=True)[:top_k]
