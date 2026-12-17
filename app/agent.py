"""LangGraph corrective RAG loop (Agentic RAG Step 2, 2026-12-17).

Flow: retrieve -> grade -> answer | rewrite -> retrieve (max 2 loops)
-> refuse. Grading uses the same refusal threshold as before, so an
unanswerable question still refuses. A rewrite only changes the
retrieval query; it never adds facts to the answer, which stays
grounded in retrieved chunks with citation validation.
"""
import re
from typing import TypedDict

from langgraph.graph import END, StateGraph

from .llm import (REFUSAL, extractive_answer, map_fuzzy_citations, map_numbered_citations,
                  normalize_citations, route_question, validate_citations)
from .search import confidence_label, hybrid_search

MAX_REWRITE_LOOPS = 2

_STOP = {
    "how", "what", "where", "when", "which", "does", "did", "the", "a",
    "an", "is", "are", "was", "were", "he", "his", "him", "in", "on",
    "at", "of", "to", "for", "and", "or", "with", "about", "tell",
    "me", "please", "can", "you", "do", "get", "got",
}


def keyword_rewrite(question: str) -> str:
    """Deterministic fallback rewrite: content words only.

    Used when no LLM is configured or the LLM rewrite fails. CV chunks
    are keyword dense, so dropping question words often lifts the
    hybrid score above the refusal threshold.
    """
    words = [w for w in re.findall(r"[A-Za-z0-9+#.]+", question)
             if w.lower() not in _STOP]
    return " ".join(words) or question


class AgentState(TypedDict, total=False):
    document_id: str
    question: str
    query: str
    hits: list
    best: float
    relevant: bool
    loops: int
    answer: str
    citations: list
    mode: str
    confidence: str
    model_used: str | None
    model_route: str
    routing_reason: str


def build_agent(repository, embedder, llm_client, settings):
    """Compile the corrective graph with injected dependencies."""

    def retrieve(state: AgentState) -> AgentState:
        hits = hybrid_search(repository, embedder, state["document_id"],
                             state["query"])
        # Merge with earlier loops so a good chunk found by any query
        # stays available for the answer. Keep the best relevance seen.
        merged = {h.chunk.id: h for h in state.get("hits", [])}
        for hit in hits:
            old = merged.get(hit.chunk.id)
            if old is None or hit.relevance > old.relevance:
                merged[hit.chunk.id] = hit
        merged_hits = sorted(merged.values(),
                             key=lambda h: h.relevance, reverse=True)[:5]
        best = merged_hits[0].relevance if merged_hits else 0.0
        return {"hits": merged_hits, "best": best}

    def grade(state: AgentState) -> AgentState:
        # Same safety bar as Phase 1. Rewriting gets more chances to
        # find relevant chunks; it does not lower the bar.
        return {"relevant": bool(state["hits"])
                and state["best"] >= settings.refusal_threshold}

    def rewrite(state: AgentState) -> AgentState:
        query = None
        if llm_client is not None and hasattr(llm_client, "rewrite"):
            try:
                query = llm_client.rewrite(state["question"])
            except Exception:
                query = None
        if not query or query.strip().lower() == state["query"].strip().lower():
            query = keyword_rewrite(state["question"])
            if query.strip().lower() == state["query"].strip().lower():
                # Second loop: widen with CV section words.
                query = query + " experience projects skills"
        return {"query": query, "loops": state.get("loops", 0) + 1}

    def refuse(state: AgentState) -> AgentState:
        # Exact refusal, never with a citation attached. The salary
        # question failed eval on 2026-12-17 because the LLM refusal
        # carried a citation id.
        return {"answer": REFUSAL, "citations": [],
                "mode": "refused_below_threshold", "confidence": "low",
                "model_used": None, "model_route": "none",
                "routing_reason": "below_threshold"}

    def call_answer(question, hits, route, reminder=""):
        try:
            return llm_client.answer(question, hits, reminder=reminder,
                                     model_route=route)
        except TypeError:
            try:
                return llm_client.answer(question, hits, reminder=reminder)
            except TypeError:
                return llm_client.answer(question, hits)

    def answer(state: AgentState) -> AgentState:
        hits = state["hits"]
        route, reason = route_question(state["question"], hits,
                                       state.get("loops", 0))
        model_used = None
        if llm_client is not None:
            if hasattr(llm_client, "model_for"):
                model_used = llm_client.model_for(route)
            text = call_answer(state["question"], hits, route)
            mode = "groq"
        else:
            text = extractive_answer(hits, state["question"])
            mode = "extractive_fallback_no_llm_key"
        routing = {"model_used": model_used, "model_route": route,
                   "routing_reason": reason}
        text = normalize_citations(text).strip()
        # Refusal in any form becomes the exact refusal, no citation.
        bare = re.sub(r"\[[0-9a-fA-F-]{36}\]", "", text).strip()
        if bare == REFUSAL or text.startswith(REFUSAL):
            return {"answer": REFUSAL, "citations": [],
                    "mode": "refused", "confidence": "low", **routing}
        text = map_fuzzy_citations(map_numbered_citations(text, hits), hits)
        cited = validate_citations(text, hits)
        if cited is None and llm_client is not None:
            # One retry with an explicit citation reminder. Temperature
            # is 0, so the same prompt would repeat the same mistake.
            retry = call_answer(
                state["question"], hits, route,
                reminder="\nCite every claim with the exact chunk "
                         "id in square brackets, for example "
                         f"[{hits[0].chunk.id}]. Do not use [1] style.")
            retry = map_fuzzy_citations(map_numbered_citations(
                normalize_citations(retry).strip(), hits), hits)
            bare_retry = re.sub(r"\[[0-9a-fA-F-]{36}\]", "", retry).strip()
            if bare_retry == REFUSAL or retry.startswith(REFUSAL):
                return {"answer": REFUSAL, "citations": [],
                        "mode": "refused", "confidence": "low", **routing}
            cited = validate_citations(retry, hits)
            if cited is not None:
                text = retry
        if cited is None:
            # LLM wrote a substantive answer but citation validation
            # failed twice (HireLens eval failures 2026-12-17, while
            # the same questions passed manually). Fall back to a
            # grounded extract from the best chunk instead of refusing
            # a question the CV clearly answers. Refusals never reach
            # here; they returned above.
            if len(text) > 40:
                text = extractive_answer(hits, state["question"])
                cited = validate_citations(text, hits)
                if cited is not None:
                    mode = "extractive_fallback_invalid_citation"
            if cited is None:
                return {"answer": REFUSAL, "citations": [],
                        "mode": "refused_invalid_citation",
                        "confidence": "low", **routing}
        by_id = {h.chunk.id: h.chunk for h in hits}
        citations = [{
            "chunk_id": cid,
            "section_title": by_id[cid].section_title,
            "page_number": by_id[cid].page_number,
            "text": by_id[cid].text,
        } for cid in cited]
        return {"answer": text, "citations": citations, "mode": mode,
                "confidence": confidence_label(state["best"]), **routing}

    def route(state: AgentState) -> str:
        if state["relevant"]:
            return "answer"
        if state.get("loops", 0) < MAX_REWRITE_LOOPS:
            return "rewrite"
        return "refuse"

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_node("answer", answer)
    graph.add_node("refuse", refuse)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", route,
                                {"answer": "answer", "rewrite": "rewrite",
                                 "refuse": "refuse"})
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("answer", END)
    graph.add_edge("refuse", END)
    return graph.compile()


def run_agent(agent, document_id: str, question: str) -> AgentState:
    return agent.invoke({
        "document_id": document_id,
        "question": question,
        "query": question,
        "hits": [],
        "loops": 0,
    })
