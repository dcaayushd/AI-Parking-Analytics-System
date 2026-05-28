from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentGrade:
    relevant: bool
    score: float
    reason: str


class DocumentGrader:
    def grade(self, query: str, document_text: str) -> DocumentGrade:
        query_terms = set(query.lower().split())
        doc_terms = set(document_text.lower().split())
        overlap = query_terms & doc_terms
        if not query_terms:
            return DocumentGrade(False, 0.0, "Empty query.")
        score = len(overlap) / len(query_terms)
        return DocumentGrade(
            relevant=score >= 0.2,
            score=score,
            reason=f"Matched {len(overlap)} of {len(query_terms)} query terms.",
        )
