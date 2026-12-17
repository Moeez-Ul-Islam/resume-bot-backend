import os
from dataclasses import dataclass


@dataclass
class Settings:
    database_url: str | None = None
    neon_http: bool = False  # Neon serverless HTTPS SQL transport
    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-120b"
    embedding_backend: str = "auto"  # auto | sentence | fastembed | hash
    refusal_threshold: float = 0.25
    rate_limit_per_minute: int = 60
    max_upload_bytes: int = 4 * 1024 * 1024  # Vercel body limit 4.5 MB
    max_pdf_pages: int = 5
    max_chunks_per_document: int = 250
    llm_timeout_seconds: float = 30.0
    retention_hours: int = 24

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            database_url=os.getenv("DATABASE_URL") or None,
            neon_http=os.getenv("NEON_HTTP", "").lower() in ("1", "true", "yes"),
            groq_api_key=os.getenv("GROQ_API_KEY") or None,
            groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            embedding_backend=os.getenv("EMBEDDING_BACKEND", "auto"),
            refusal_threshold=float(os.getenv("REFUSAL_THRESHOLD", "0.25")),
            rate_limit_per_minute=int(os.getenv("RATE_LIMIT_PER_MINUTE", "60")),
        )
