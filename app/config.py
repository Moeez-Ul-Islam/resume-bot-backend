import os
from dataclasses import dataclass


@dataclass
class Settings:
    database_url: str | None = None
    neon_http: bool = False  # Neon serverless HTTPS SQL transport
    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-120b"  # complex questions
    # llama-3.1-8b-instant retired on free tier 2026-08-16; Groq
    # recommends openai/gpt-oss-20b as the small replacement.
    groq_model_small: str = "openai/gpt-oss-20b"  # simple + rewrite
    embedding_backend: str = "auto"  # auto | sentence | fastembed | hash
    refusal_threshold: float = 0.25
    rate_limit_per_minute: int = 60
    max_upload_bytes: int = 4 * 1024 * 1024  # Vercel body limit 4.5 MB
    max_pdf_pages: int = 5
    max_chunks_per_document: int = 250
    llm_timeout_seconds: float = 30.0
    retention_hours: int = 24
    # Seeded permanent CV the read-only MCP ask_cv tool answers from.
    mcp_document_id: str = "867b6cf3-5e47-4002-a87f-a8f717c93d47"
    mcp_rate_limit_per_minute: int = 20

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            database_url=os.getenv("DATABASE_URL") or None,
            neon_http=os.getenv("NEON_HTTP", "").lower() in ("1", "true", "yes"),
            groq_api_key=os.getenv("GROQ_API_KEY") or None,
            groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            groq_model_small=os.getenv("GROQ_MODEL_SMALL",
                                       "openai/gpt-oss-20b"),
            embedding_backend=os.getenv("EMBEDDING_BACKEND", "auto"),
            refusal_threshold=float(os.getenv("REFUSAL_THRESHOLD", "0.25")),
            rate_limit_per_minute=int(os.getenv("RATE_LIMIT_PER_MINUTE", "60")),
            mcp_document_id=os.getenv(
                "MCP_DOCUMENT_ID",
                "867b6cf3-5e47-4002-a87f-a8f717c93d47"),
            mcp_rate_limit_per_minute=int(
                os.getenv("MCP_RATE_LIMIT_PER_MINUTE", "20")),
        )
