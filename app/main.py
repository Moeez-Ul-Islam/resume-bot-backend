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
from .llm import GroqClient
from .models import Document, new_id
from .repository import make_repository
from .agent import build_agent, run_agent
from .mcp_server import handle_mcp_message, parse_mcp_body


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
                                settings.llm_timeout_seconds,
                                small_model=settings.groq_model_small)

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
    agent = build_agent(repository, embedder, llm_client, settings)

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
            "groq_model": settings.groq_model,
            "groq_model_small": settings.groq_model_small,
            "mcp": {"endpoint": "/mcp", "tools": ["ask_cv"],
                    "read_only": True},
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
        try:
            result = run_agent(agent, body.document_id, body.question)
        except Exception:
            import traceback
            traceback.print_exc()
            return error_response(502, "llm_unavailable",
                                  "Answer service is unavailable.")
        hits = result.get("hits", [])
        return {
            "answer": result["answer"],
            "citations": result["citations"],
            "confidence": result["confidence"],
            "mode": result["mode"],
            "retrieval_loops": result.get("loops", 0),
            "model_used": result.get("model_used"),
            "model_route": result.get("model_route"),
            "routing_reason": result.get("routing_reason"),
            "retrieved_chunk_ids": [h.chunk.id for h in hits],
            "response_time_ms": round((time.time() - started) * 1000),
        }

    mcp_hits_by_ip: dict[str, deque] = defaultdict(deque)

    @app.post("/mcp")
    async def mcp_endpoint(request: Request):
        # Stricter per-IP limit than the general API: ask_cv spends
        # Groq quota, and MCP clients can loop tools automatically.
        ip = request.client.host if request.client else "unknown"
        now = time.time()
        window = mcp_hits_by_ip[ip]
        while window and window[0] < now - 60:
            window.popleft()
        if len(window) >= settings.mcp_rate_limit_per_minute:
            return error_response(429, "rate_limited",
                                  "Too many MCP requests. Try again "
                                  "in a minute.")
        window.append(now)
        messages, error = parse_mcp_body(await request.body())
        if error is not None:
            return JSONResponse(status_code=400, content=error)
        cleanup_expired()
        responses = []
        for message in messages:
            response = handle_mcp_message(
                message, agent=agent, repository=repository,
                document_id=settings.mcp_document_id)
            if response is not None:
                responses.append(response)
        if not responses:  # notifications only
            return JSONResponse(status_code=202, content=None)
        body = responses[0] if len(responses) == 1 else responses
        return JSONResponse(content=body)

    @app.get("/mcp")
    def mcp_get():
        # Stateless JSON only; no server-sent-event stream is offered.
        return error_response(405, "method_not_allowed",
                              "MCP endpoint is POST only (stateless "
                              "JSON-RPC, no SSE stream).")

    return app


app = create_app()
