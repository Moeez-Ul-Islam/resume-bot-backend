"""Section-aware chunking. Keeps section title and page number per chunk."""
import re

from .models import Chunk, new_id

KNOWN_SECTIONS = {
    "summary", "profile", "objective", "experience", "work experience",
    "professional experience", "employment history", "projects",
    "personal projects", "skills", "technical skills", "education",
    "certifications", "certificates", "languages", "achievements",
    "key achievements", "publications", "volunteering", "interests",
    "references", "contact", "memberships",
}

MAX_CHUNK_CHARS = 700
OVERLAP_CHARS = 100


def _heading(line: str) -> str | None:
    text = line.strip().strip(":").strip()
    if not text or len(text) > 60:
        return None
    if text.lower() in KNOWN_SECTIONS:
        return text.title()
    # Short ALL-CAPS line with no sentence punctuation reads as a heading.
    if text.isupper() and len(text.split()) <= 5 and not re.search(r"[.!?]", text):
        return text.title()
    return None


def split_sections(pages: list[tuple[int, str]]) -> list[tuple[str, int, str]]:
    """Return (section_title, page_number, text) blocks."""
    blocks: list[tuple[str, int, str]] = []
    section = "General"
    buffer: list[str] = []
    buffer_page = pages[0][0] if pages else 1

    def flush():
        text = "\n".join(buffer).strip()
        if text:
            blocks.append((section, buffer_page, text))

    for page_no, page_text in pages:
        for line in page_text.splitlines():
            heading = _heading(line)
            if heading:
                flush()
                buffer = []
                section = heading
                buffer_page = page_no
            else:
                if not buffer:
                    buffer_page = page_no
                buffer.append(line)
    flush()
    return blocks


def _split_long(text: str, max_chars: int = MAX_CHUNK_CHARS,
                overlap: int = OVERLAP_CHARS) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            cut = text.rfind(". ", start, end)
            if cut <= start:
                cut = text.rfind(" ", start, end)
            if cut > start:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return parts


def chunk_pages(document_id: str, pages: list[tuple[int, str]],
                max_chunks: int = 250) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section, page_no, text in split_sections(pages):
        for piece in _split_long(text):
            if not piece.strip():
                continue
            chunks.append(Chunk(
                id=new_id(), document_id=document_id,
                chunk_index=len(chunks), section_title=section,
                page_number=page_no, text=piece,
            ))
            if len(chunks) >= max_chunks:
                return chunks
    return chunks
