"""Upload validation and text extraction. PDF via pypdf. No OCR."""
import io


class UploadError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


ALLOWED = {".pdf": "pdf", ".txt": "txt", ".md": "md"}


def detect_type(file_name: str, data: bytes) -> str:
    lower = file_name.lower()
    ext = next((e for e in ALLOWED if lower.endswith(e)), None)
    if ext is None:
        raise UploadError("unsupported_file_type",
                          "Only PDF, TXT and MD files are allowed.")
    file_type = ALLOWED[ext]
    # Check content, not only the extension.
    if file_type == "pdf" and not data.startswith(b"%PDF"):
        raise UploadError("invalid_pdf", "File is not a valid PDF.")
    if file_type in ("txt", "md") and b"\x00" in data[:4096]:
        raise UploadError("invalid_text_file", "File is not plain text.")
    return file_type


def extract_pages(file_type: str, data: bytes,
                  max_pdf_pages: int = 5) -> list[tuple[int, str]]:
    if file_type == "pdf":
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(data))
        except Exception:
            raise UploadError("invalid_pdf", "PDF could not be read.")
        if len(reader.pages) > max_pdf_pages:
            raise UploadError(
                "too_many_pages",
                f"PDF has {len(reader.pages)} pages. Limit is {max_pdf_pages}.",
            )
        pages = [(i + 1, page.extract_text() or "")
                 for i, page in enumerate(reader.pages)]
        if not any(text.strip() for _, text in pages):
            raise UploadError(
                "scanned_pdf_no_text",
                "No text found in this PDF. It looks scanned. "
                "OCR is not supported yet, please upload a text PDF.",
            )
        return pages
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise UploadError("invalid_text_file", "Text file must be UTF-8.")
    if not text.strip():
        raise UploadError("empty_file", "File is empty.")
    # TXT/MD page estimate: about 3000 characters per CV page.
    # Same 5 page limit as PDF, so 15000 characters maximum.
    chars_per_page = 3000
    page_count = -(-len(text) // chars_per_page)
    if page_count > max_pdf_pages:
        raise UploadError(
            "too_many_pages",
            f"Text is about {page_count} pages. Limit is {max_pdf_pages}.",
        )
    return [(i + 1, text[i * chars_per_page:(i + 1) * chars_per_page])
            for i in range(page_count)]
