"""Storage layer.

PostgresRepository is the production path (PostgreSQL + pgvector,
DATABASE_URL). InMemoryRepository is a clearly labelled fallback for
local development and tests only. It loses data on restart.
"""
import math
from collections import Counter
from datetime import datetime, timezone

from .embeddings import raw_tokens, tokenize
from .models import Chunk, Document


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def keyword_overlap(query: str, text: str) -> float:
    """Share of query terms present in text. 0..1."""
    terms = set(tokenize(query))
    if not terms:
        return 0.0
    present = terms & set(tokenize(text))
    return len(present) / len(terms)


class InMemoryRepository:
    """DEV/TEST ONLY. Not durable, not for production."""

    mode = "in_memory_dev_only"

    def __init__(self):
        self.documents: dict[str, Document] = {}
        self.chunks: dict[str, list[Chunk]] = {}

    def health(self) -> bool:
        return True

    def create_document(self, doc: Document, chunks: list[Chunk]) -> None:
        doc.chunk_count = len(chunks)
        self.documents[doc.id] = doc
        self.chunks[doc.id] = list(chunks)

    def get_document(self, document_id: str) -> Document | None:
        return self.documents.get(document_id)

    def delete_document(self, document_id: str) -> bool:
        existed = self.documents.pop(document_id, None) is not None
        self.chunks.pop(document_id, None)
        return existed

    def delete_expired(self, now: datetime | None = None) -> int:
        now = now or datetime.now(timezone.utc)
        expired = [doc_id for doc_id, doc in self.documents.items()
                   if not doc.is_permanent and doc.expires_at is not None
                   and doc.expires_at <= now]
        for doc_id in expired:
            self.delete_document(doc_id)
        return len(expired)

    def search_vector(self, document_id: str, embedding: list[float],
                      limit: int = 20) -> list[tuple[Chunk, float]]:
        scored = [(c, cosine(embedding, c.embedding))
                  for c in self.chunks.get(document_id, [])]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]

    def search_keyword(self, document_id: str, query: str,
                       limit: int = 20) -> list[tuple[Chunk, float]]:
        terms = Counter(tokenize(query))
        scored = []
        for chunk in self.chunks.get(document_id, []):
            counts = Counter(tokenize(f"{chunk.section_title}: {chunk.text}"))
            score = sum(min(counts[t], 3) for t in terms)
            if score > 0:
                scored.append((chunk, float(score)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]


class PostgresRepository:
    """PostgreSQL + pgvector. Requires schema.sql applied first.

    Transport is direct psycopg by default. NeonHttpRepository below
    swaps only the transport for Neon's serverless HTTP SQL endpoint,
    which works where outbound TCP 5432 is blocked.
    """

    mode = "postgres_pgvector"

    def __init__(self, database_url: str):
        self._url = database_url

    def _execute(self, sql: str, params: tuple = ()):
        """Run one statement. Returns (rows, rowcount)."""
        import psycopg

        with psycopg.connect(self._url, connect_timeout=30) as conn:
            cur = conn.execute(sql, params)
            rows = cur.fetchall() if cur.description else []
            rowcount = cur.rowcount
            conn.commit()
        return rows, rowcount

    def health(self) -> bool:
        try:
            self._execute("SELECT 1")
            return True
        except Exception:
            return False

    def create_document(self, doc: Document, chunks: list[Chunk]) -> None:
        doc.chunk_count = len(chunks)
        self._execute(
            "INSERT INTO documents (id, file_name, file_type, page_count,"
            " chunk_count, status, is_permanent, expires_at)"
            " VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
            (doc.id, doc.file_name, doc.file_type, doc.page_count,
             doc.chunk_count, doc.status, doc.is_permanent,
             doc.expires_at.isoformat() if doc.expires_at else None),
        )
        for c in chunks:
            vector = "[" + ",".join(str(v) for v in c.embedding) + "]"
            self._execute(
                "INSERT INTO chunks (id, document_id, chunk_index,"
                " section_title, page_number, chunk_text, embedding,"
                " search_vector) VALUES (%s,%s,%s,%s,%s,%s,%s::vector,"
                " to_tsvector('english', %s))",
                (c.id, c.document_id, c.chunk_index, c.section_title,
                 c.page_number, c.text, vector,
                 f"{c.section_title}: {c.text}"),
            )

    def get_document(self, document_id: str) -> Document | None:
        rows, _ = self._execute(
            "SELECT id, file_name, file_type, page_count, chunk_count,"
            " status, is_permanent, expires_at"
            " FROM documents WHERE id = %s", (document_id,))
        if not rows:
            return None
        row = rows[0]
        expires = row[7]
        if isinstance(expires, str):
            expires = datetime.fromisoformat(expires.replace("Z", "+00:00"))
        return Document(id=str(row[0]), file_name=row[1], file_type=row[2],
                        page_count=int(row[3]), chunk_count=int(row[4]),
                        status=row[5], is_permanent=bool(row[6]),
                        expires_at=expires)

    def delete_document(self, document_id: str) -> bool:
        _, rowcount = self._execute(
            "DELETE FROM documents WHERE id = %s", (document_id,))
        return rowcount > 0

    def delete_expired(self, now: datetime | None = None) -> int:
        _, rowcount = self._execute(
            "DELETE FROM documents WHERE is_permanent = false"
            " AND expires_at IS NOT NULL AND expires_at <= now()")
        return int(rowcount or 0)

    def _row_chunk(self, row) -> Chunk:
        return Chunk(id=str(row[0]), document_id=str(row[1]),
                     chunk_index=int(row[2]), section_title=row[3],
                     page_number=int(row[4]), text=row[5])

    def search_vector(self, document_id: str, embedding: list[float],
                      limit: int = 20) -> list[tuple[Chunk, float]]:
        vector = "[" + ",".join(str(v) for v in embedding) + "]"
        rows, _ = self._execute(
            "SELECT id, document_id, chunk_index, section_title, page_number,"
            " chunk_text, 1 - (embedding <=> %s::vector) AS score"
            " FROM chunks WHERE document_id = %s"
            " ORDER BY embedding <=> %s::vector LIMIT %s",
            (vector, document_id, vector, limit))
        return [(self._row_chunk(r), float(r[6])) for r in rows]

    def search_keyword(self, document_id: str, query: str,
                       limit: int = 20) -> list[tuple[Chunk, float]]:
        # OR semantics: plainto_tsquery ANDs every term, so a
        # paraphrased question with one matching term got no keyword
        # hits at all. Terms are alphanumeric from tokenize, safe to join.
        terms = sorted(set(raw_tokens(query)))  # Postgres stems these
        if not terms:
            return []
        tsquery = " | ".join(terms)
        rows, _ = self._execute(
            "SELECT id, document_id, chunk_index, section_title, page_number,"
            " chunk_text,"
            " ts_rank_cd(search_vector, to_tsquery('english', %s)) AS score"
            " FROM chunks WHERE document_id = %s"
            " AND search_vector @@ to_tsquery('english', %s)"
            " ORDER BY score DESC LIMIT %s",
            (tsquery, document_id, tsquery, limit))
        return [(self._row_chunk(r), float(r[6])) for r in rows]


class NeonHttpRepository(PostgresRepository):
    """Same SQL over Neon's serverless HTTP endpoint (HTTPS only).

    The connection URI is sent only in the Neon-Connection-String
    header to the Neon endpoint host itself. Never logged.
    """

    mode = "postgres_pgvector_neon_http"

    def _execute(self, sql: str, params: tuple = ()):
        import json
        import urllib.request
        from urllib.parse import urlparse

        host = urlparse(self._url).hostname
        if not host or not host.endswith(".neon.tech"):
            raise ValueError("Neon HTTP transport requires a neon.tech host")
        # Translate psycopg %s placeholders to $1..$n.
        parts = sql.split("%s")
        translated = parts[0] + "".join(
            f"${i + 1}{part}" for i, part in enumerate(parts[1:]))
        body = json.dumps({"query": translated,
                           "params": list(params)}).encode()
        req = urllib.request.Request(
            f"https://{host}/sql", data=body, method="POST",
            headers={"Content-Type": "application/json",
                     "Neon-Connection-String": self._url,
                     "Neon-Raw-Text-Output": "true",
                     "Neon-Array-Mode": "true"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler())
        with opener.open(req, timeout=60) as response:
            payload = json.loads(response.read().decode())
        return payload.get("rows", []), int(payload.get("rowCount") or 0)


def make_repository(database_url: str | None, neon_http: bool = False):
    if database_url and neon_http:
        return NeonHttpRepository(database_url)
    if database_url:
        return PostgresRepository(database_url)
    return InMemoryRepository()
