"""Resume Bot Phase 1 backend. FastAPI, hybrid RAG, grounded answers."""
import time
from collections import defaultdict, deque

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .chunking import chunk_pages
from .cv_check import is_cv
from .config import Settings
from .embeddings import make_embedder
from .extraction import UploadError, detect_type, extract_pages
from .llm import (REFUSAL, GroqClient, extractive_answer,
                  normalize_citations, validate_citations)
from .models import Document, new_id
from .repository import make_repository
from .search import confidence_label, hybrid_search


class AskRequest(BaseModel):
    document_id: str
    question: str = Field(min_length=1, max_length=1000)


def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status,
                        content={"error": {"code": code, "message": message}})


def create_app(settings: Settings | None = None, repository=None,
               embedder=None, llm_client=None) -> FastAPI:
    settings = settings or Settings.from_env()
    repository = repository or make_repository(settings.database_url,
                                               settings.neon_http)
    embedder = embedder or make_embedder(settings.embedding_backend)
    if llm_client is None and settings.groq_api_key:
        llm_client = GroqClient(settings.groq_api_key, settings.groq_model,
                                settings.llm_timeout_seconds)

    app = FastAPI(title="Resume Bot Phase 1")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "https://moeez-ul-islam.github.io",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://localhost:5500",
            "http://127.0.0.1:5500",
        ],
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )
    app.state.settings = settings
    app.state.repository = repository
    app.state.embedder = embedder
    app.state.llm_client = llm_client

    hits_by_ip: dict[str, deque] = defaultdict(deque)

    @app.middleware("http")
    async def rate_limit(request: Request, call_next):
        ip = request.client.host if request.client else "unknown"
        now = time.time()
        window = hits_by_ip[ip]
        while window and window[0] < now - 60:
            window.popleft()
        if len(window) >= settings.rate_limit_per_minute:
            return error_response(429, "rate_limited",
                                  "Too many requests. Try again in a minute.")
        window.append(now)
        return await call_next(request)

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        import traceback
        traceback.print_exc()
        return error_response(500, "internal_error",
                              "Something went wrong.")

    def cleanup_expired():
        # Opportunistic retention sweep. Serverless has no cron in
        # Phase 1, so expired uploads are deleted on traffic.
        try:
            repository.delete_expired()
        except Exception:
            pass  # cleanup must never break a request

    @app.get("/health")
    def health():
        cleanup_expired()
        db_ok = repository.health()
        return {
            "status": "ok" if db_ok else "degraded",
            "database": "ok" if db_ok else "unavailable",
            "storage_mode": repository.mode,
            "embedding_backend": embedder.name,
            "llm_mode": "groq" if llm_client else "extractive_fallback_no_llm_key",
        }

    @app.post("/documents", status_code=201)
    async def upload(file: UploadFile = File(...)):
        cleanup_expired()
        data = await file.read()
        if len(data) > settings.max_upload_bytes:
            return error_response(413, "file_too_large",
                                  "File is larger than 4 MB.")
        if not data:
            return error_response(400, "empty_file", "File is empty.")
        try:
            file_type = detect_type(file.filename or "", data)
            pages = extract_pages(file_type, data, settings.max_pdf_pages)
        except UploadError as exc:
            return error_response(400, exc.code, exc.message)

        full_text = "\n".join(text for _, text in pages)
        if not is_cv(full_text, file.filename or ""):
            return error_response(
                400, "not_a_cv",
                "This does not look like a CV. Please upload a CV with "
                "experience, education or skills sections.")
        document_id = new_id()  # random, unguessable
        chunks = chunk_pages(document_id, pages,
                             settings.max_chunks_per_document)
        if not chunks:
            return error_response(400, "no_text", "No usable text found.")
        embeddings = embedder.embed(
            [f"{c.section_title}: {c.text}" for c in chunks])
        for chunk, vector in zip(chunks, embeddings):
            chunk.embedding = vector
        doc = Document(id=document_id, file_name=file.filename or "upload",
                       file_type=file_type, page_count=len(pages))
        repository.create_document(doc, chunks)
        return {"document_id": doc.id, "file_name": doc.file_name,
                "file_type": doc.file_type, "page_count": doc.page_count,
                "chunk_count": doc.chunk_count, "status": doc.status,
                "expires_at": doc.expires_at.isoformat() if doc.expires_at else None}

    @app.get("/documents/{document_id}")
    def get_document(document_id: str):
        doc = repository.get_document(document_id)
        if doc is None:
            return error_response(404, "not_found", "Document not found.")
        return {"document_id": doc.id, "file_name": doc.file_name,
                "file_type": doc.file_type, "page_count": doc.page_count,
                "chunk_count": doc.chunk_count, "status": doc.status}

    @app.delete("/documents/{document_id}")
    def delete_document(document_id: str):
        if not repository.delete_document(document_id):
            return error_response(404, "not_found", "Document not found.")
        return {"deleted": True, "document_id": document_id}

    @app.post("/ask")
    def ask(body: AskRequest):
        cleanup_expired()
        started = time.time()
        doc = repository.get_document(body.document_id)
        if doc is None:
            return error_response(404, "not_found", "Document not found.")
        hits = hybrid_search(repository, embedder, body.document_id,
                             body.question)
        best = hits[0].relevance if hits else 0.0

        def respond(answer, citations, mode, confidence):
            return {
                "answer": answer,
                "citations": citations,
                "confidence": confidence,
                "mode": mode,
                "retrieved_chunk_ids": [h.chunk.id for h in hits],
                "response_time_ms": round((time.time() - started) * 1000),
            }

        # Refusal threshold runs before any LLM call.
        if not hits or best < settings.refusal_threshold:
            return respond(REFUSAL, [], "refused_below_threshold", "low")

        if llm_client is not None:
            try:
                answer = llm_client.answer(body.question, hits)
            except Exception:
                return error_response(502, "llm_unavailable",
                                      "Answer service is unavailable.")
            mode = "groq"
        else:
            answer = extractive_answer(hits, body.question)
            mode = "extractive_fallback_no_llm_key"

        if answer.strip() == REFUSAL:
            return respond(REFUSAL, [], mode, "low")
        answer = normalize_citations(answer)
        cited = validate_citations(answer, hits)
        if cited is None:
            # Uncited or fake-citation answer never reaches the user.
            return respond(REFUSAL, [], "refused_invalid_citation", "low")
        by_id = {h.chunk.id: h.chunk for h in hits}
        citations = [{
            "chunk_id": cid,
            "section_title": by_id[cid].section_title,
            "page_number": by_id[cid].page_number,
            "text": by_id[cid].text,
        } for cid in cited]
        return respond(answer, citations, mode, confidence_label(best))

    return app


app = create_app()
