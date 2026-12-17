from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import uuid


def new_id() -> str:
    return str(uuid.uuid4())


@dataclass
class Document:
    id: str
    file_name: str
    file_type: str
    page_count: int
    chunk_count: int = 0
    status: str = "ready"
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    is_permanent: bool = False  # Moeez's own CV never expires
    expires_at: datetime | None = None  # set to created + 24h on upload

    def __post_init__(self):
        if not self.is_permanent and self.expires_at is None:
            self.expires_at = self.created_at + timedelta(hours=24)


@dataclass
class Chunk:
    id: str
    document_id: str
    chunk_index: int
    section_title: str
    page_number: int
    text: str
    embedding: list[float] = field(default_factory=list)


@dataclass
class ScoredChunk:
    chunk: Chunk
    vector_score: float = 0.0
    keyword_score: float = 0.0
    rrf_score: float = 0.0
    relevance: float = 0.0
