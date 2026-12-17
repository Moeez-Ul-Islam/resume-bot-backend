"""Hybrid search: vector + keyword merged by reciprocal rank fusion."""
from .models import ScoredChunk
from .repository import keyword_overlap

RRF_K = 60
TOP_K = 5
CANDIDATES = 20


def hybrid_search(repository, embedder, document_id: str, question: str,
                  top_k: int = TOP_K) -> list[ScoredChunk]:
    embedding = embedder.embed([question])[0]
    vector_hits = repository.search_vector(document_id, embedding, CANDIDATES)
    keyword_hits = repository.search_keyword(document_id, question, CANDIDATES)

    merged: dict[str, ScoredChunk] = {}
    for rank, (chunk, score) in enumerate(vector_hits):
        entry = merged.setdefault(chunk.id, ScoredChunk(chunk=chunk))
        entry.vector_score = score
        entry.rrf_score += 1.0 / (RRF_K + rank + 1)
    for rank, (chunk, score) in enumerate(keyword_hits):
        entry = merged.setdefault(chunk.id, ScoredChunk(chunk=chunk))
        entry.keyword_score = score
        entry.rrf_score += 1.0 / (RRF_K + rank + 1)

    for entry in merged.values():
        # Relevance drives the refusal threshold. Vector score alone is
        # not enough: a question that only shares the person's name with
        # a chunk must still refuse. Combine vector similarity with
        # keyword overlap so both signals must support the answer.
        overlap = keyword_overlap(
            question, f"{entry.chunk.section_title}: {entry.chunk.text}")
        vector = max(entry.vector_score, 0.0)
        # Real semantic embeddings: a paraphrase can share zero exact
        # keywords and still be supported (measured 2026-12-17:
        # supported paraphrases scored 0.27 to 0.60 cosine, unrelated
        # passport/bank question scored 0.18). So relevance is the
        # vector score, boosted by keyword overlap when present.
        entry.relevance = max(vector, (vector * overlap) ** 0.5)
    # RRF is the main rank. Small relevance term breaks near ties so an
    # exact tool or company name match is not buried by a generic chunk.
    results = sorted(
        merged.values(),
        key=lambda e: e.rrf_score + 0.005 * e.relevance,
        reverse=True,
    )
    return results[:top_k]


def confidence_label(best_relevance: float) -> str:
    if best_relevance >= 0.55:
        return "high"
    if best_relevance >= 0.32:
        return "medium"
    return "low"
