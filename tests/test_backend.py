import io

import pytest
from fastapi.testclient import TestClient

from app.chunking import chunk_pages
from app.config import Settings
from app.embeddings import HashingEmbedder
from app.llm import REFUSAL, validate_citations
from app.main import create_app
from app.repository import InMemoryRepository
from app.search import hybrid_search

CV_A = """Summary
Backend developer who builds Django and PostgreSQL systems.

Experience
IZI Topup. Built web tasks with Django and PostgreSQL. Spoke with clients on calls.

Projects
HireLens AI. Next.js frontend with Django REST backend and Neon PostgreSQL.

Education
BS IT, University of the Punjab, CGPA 3.08.
"""

CV_B = """Experience
Marine biologist studying coral reefs and ocean tides in Karachi harbour.

Skills
Scuba diving, plankton sampling, tide charts.
"""


def make_client(**settings_kwargs):
    settings = Settings(embedding_backend="hash", **settings_kwargs)
    app = create_app(settings=settings, repository=InMemoryRepository(),
                     embedder=HashingEmbedder())
    return TestClient(app)


def upload(client, name="cv.txt", text=CV_A):
    return client.post("/documents",
                       files={"file": (name, io.BytesIO(text.encode()))})


# Chunking

def test_chunking_keeps_section_and_page_metadata():
    chunks = chunk_pages("doc1", [(1, CV_A), (2, "Skills\nPython, Docker, n8n.")])
    sections = {c.section_title for c in chunks}
    assert "Experience" in sections
    assert "Projects" in sections
    skills = [c for c in chunks if c.section_title == "Skills"]
    assert skills and skills[0].page_number == 2
    assert all(c.document_id == "doc1" for c in chunks)


def test_chunking_splits_long_section_with_overlap():
    long_text = "Experience\n" + ("Built reliable systems. " * 120)
    chunks = chunk_pages("doc1", [(1, long_text)])
    assert len(chunks) > 1
    assert all(len(c.text) <= 720 for c in chunks)


# Hybrid search

def _repo_with_two_docs():
    repo = InMemoryRepository()
    embedder = HashingEmbedder()
    from app.models import Document

    for doc_id, text in (("doc-a", CV_A), ("doc-b", CV_B)):
        chunks = chunk_pages(doc_id, [(1, text)])
        for chunk, vector in zip(chunks, embedder.embed([c.text for c in chunks])):
            chunk.embedding = vector
        repo.create_document(Document(id=doc_id, file_name="cv.txt",
                                      file_type="txt", page_count=1), chunks)
    return repo, embedder


def test_search_isolated_between_documents():
    repo, embedder = _repo_with_two_docs()
    hits = hybrid_search(repo, embedder, "doc-a", "coral reefs ocean tides")
    assert hits
    assert all(h.chunk.document_id == "doc-a" for h in hits)
    assert all("coral" not in h.chunk.text.lower() for h in hits)


def test_keyword_exact_match_finds_tool_and_company():
    repo, embedder = _repo_with_two_docs()
    hits = hybrid_search(repo, embedder, "doc-a", "HireLens PostgreSQL")
    assert hits
    assert "HireLens" in hits[0].chunk.text
    assert hits[0].keyword_score > 0


# API behaviour

def test_health_labels_dev_modes():
    client = make_client()
    data = client.get("/health").json()
    assert data["status"] == "ok"
    assert data["storage_mode"] == "in_memory_dev_only"
    assert data["embedding_backend"] == "hashing_dev_only"
    assert data["llm_mode"] == "extractive_fallback_no_llm_key"


def test_upload_ask_and_citation_validity():
    client = make_client()
    created = upload(client)
    assert created.status_code == 201
    doc_id = created.json()["document_id"]
    assert created.json()["chunk_count"] >= 3

    answer = client.post("/ask", json={
        "document_id": doc_id,
        "question": "What Django and PostgreSQL experience does he have?",
    }).json()
    assert answer["answer"] != REFUSAL
    assert answer["mode"] == "extractive_fallback_no_llm_key"
    assert answer["citations"]
    cited_ids = {c["chunk_id"] for c in answer["citations"]}
    assert cited_ids <= set(answer["retrieved_chunk_ids"])


def test_unsupported_question_refuses_before_llm():
    client = make_client()
    doc_id = upload(client).json()["document_id"]
    answer = client.post("/ask", json={
        "document_id": doc_id,
        "question": "What is the capital city of France and its population?",
    }).json()
    assert answer["answer"] == REFUSAL
    assert answer["citations"] == []
    assert answer["mode"] == "refused_below_threshold"


def test_name_only_unsupported_question_refuses():
    # Sharing only the person's name with a chunk is not support.
    client = make_client()
    doc_id = upload(client).json()["document_id"]
    answer = client.post("/ask", json={
        "document_id": doc_id,
        "question": "What is Moeez passport number and bank account balance?",
    }).json()
    assert answer["answer"] == REFUSAL
    assert answer["citations"] == []


def test_upload_validation_rejects_wrong_type_and_fake_pdf():
    client = make_client()
    bad_ext = client.post("/documents", files={
        "file": ("cv.docx", io.BytesIO(b"hello"))})
    assert bad_ext.status_code == 400
    assert bad_ext.json()["error"]["code"] == "unsupported_file_type"

    fake_pdf = client.post("/documents", files={
        "file": ("cv.pdf", io.BytesIO(b"not a pdf at all"))})
    assert fake_pdf.status_code == 400
    assert fake_pdf.json()["error"]["code"] == "invalid_pdf"


def test_upload_rejects_scanned_pdf_without_text():
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    client = make_client()
    response = client.post("/documents", files={
        "file": ("scan.pdf", io.BytesIO(buffer.getvalue()))})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "scanned_pdf_no_text"


def test_upload_rejects_oversized_file():
    client = make_client(max_upload_bytes=100)
    response = upload(client, text="x" * 500)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "file_too_large"


def test_delete_document_then_ask_404():
    client = make_client()
    doc_id = upload(client).json()["document_id"]
    deleted = client.delete(f"/documents/{doc_id}")
    assert deleted.status_code == 200
    assert client.get(f"/documents/{doc_id}").status_code == 404
    ask = client.post("/ask", json={"document_id": doc_id,
                                    "question": "Django experience?"})
    assert ask.status_code == 404
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_rate_limit_returns_clean_error():
    client = make_client(rate_limit_per_minute=2)
    assert client.get("/health").status_code == 200
    assert client.get("/health").status_code == 200
    limited = client.get("/health")
    assert limited.status_code == 429
    assert limited.json()["error"]["code"] == "rate_limited"


def test_validate_citations_rejects_fake_chunk_id():
    repo, embedder = _repo_with_two_docs()
    hits = hybrid_search(repo, embedder, "doc-a", "Django PostgreSQL")
    fake = "He knows Django [12345678-1234-1234-1234-123456789abc]."
    assert validate_citations(fake, hits) is None
    real = f"He knows Django [{hits[0].chunk.id}]."
    assert validate_citations(real, hits) == [hits[0].chunk.id]
    assert validate_citations("No citation here.", hits) is None


def test_paraphrase_relevance_uses_vector_score():
    # Regression from real-embedding test 2026-12-17: a supported
    # paraphrase can share zero exact keywords. Relevance must be the
    # vector score, not halved, or it falls below the 0.25 threshold.
    from app.models import Chunk, Document

    class StubEmbedder:
        name = "stub"
        dim = 2

        def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]

    repo = InMemoryRepository()
    chunk = Chunk(id="c1", document_id="doc-x", chunk_index=0,
                  section_title="Education", page_number=1,
                  text="BS Information Technology, University of the Punjab.")
    chunk.embedding = [0.3, 0.9539]  # cosine 0.3 with question vector
    repo.create_document(Document(id="doc-x", file_name="cv.txt",
                                  file_type="txt", page_count=1), [chunk])
    hits = hybrid_search(repo, StubEmbedder(), "doc-x",
                         "Where did he study and what degree did he complete?")
    assert hits[0].relevance >= 0.29


def test_keyword_stemming_matches_systems_to_system():
    repo, embedder = _repo_with_two_docs()
    hits = hybrid_search(repo, embedder, "doc-a",
                         "Which systems use Django?")
    assert hits
    assert any(h.keyword_score > 0 for h in hits)


def test_fullwidth_citation_brackets_normalized():
    # Regression from real Groq test 2026-12-17: gpt-oss-120b cited
    # with 【chunk-id】 instead of [chunk-id], so valid answers were
    # refused as invalid citations.
    from app.llm import normalize_citations

    repo, embedder = _repo_with_two_docs()
    hits = hybrid_search(repo, embedder, "doc-a", "Django PostgreSQL")
    answer = normalize_citations(f"He knows Django 【{hits[0].chunk.id}】.")
    assert validate_citations(answer, hits) == [hits[0].chunk.id]


def test_default_upload_limit_is_4mb_for_vercel():
    assert Settings().max_upload_bytes == 4 * 1024 * 1024


def test_fastembed_backend_selection_label():
    from app.embeddings import make_embedder

    embedder = make_embedder("fastembed")
    assert embedder.name == "fastembed-onnx/sentence-transformers/all-MiniLM-L6-v2"
    assert embedder.dim == 384


def test_expired_document_deleted_permanent_kept():
    from datetime import datetime, timedelta, timezone

    from app.models import Chunk, Document

    repo = InMemoryRepository()
    old = Document(id="old", file_name="a.txt", file_type="txt", page_count=1)
    old.expires_at = datetime.now(timezone.utc) - timedelta(hours=1)
    perm = Document(id="perm", file_name="moeez.txt", file_type="txt",
                    page_count=1, is_permanent=True)
    perm.expires_at = datetime.now(timezone.utc) - timedelta(days=30)
    fresh = Document(id="fresh", file_name="b.txt", file_type="txt",
                     page_count=1)
    for doc in (old, perm, fresh):
        repo.create_document(doc, [Chunk(
            id=f"c-{doc.id}", document_id=doc.id, chunk_index=0,
            section_title="Experience", page_number=1, text="Django work.")])
    assert repo.delete_expired() == 1
    assert repo.get_document("old") is None
    assert repo.get_document("perm") is not None
    assert repo.get_document("fresh") is not None
    assert fresh.expires_at is not None
    assert fresh.expires_at - fresh.created_at == timedelta(hours=24)


def test_health_sweep_removes_expired_upload():
    from datetime import datetime, timedelta, timezone

    repo = InMemoryRepository()
    settings = Settings(embedding_backend="hash")
    app = create_app(settings=settings, repository=repo,
                     embedder=HashingEmbedder())
    client = TestClient(app)
    doc_id = upload(client).json()["document_id"]
    repo.documents[doc_id].expires_at = (
        datetime.now(timezone.utc) - timedelta(minutes=1))
    assert client.get("/health").status_code == 200
    assert client.get(f"/documents/{doc_id}").status_code == 404


MINIMAL_CV = """Ali Khan
ali.khan@example.com
Experience
Web developer at a small studio, 2023 - Present. Built client websites.
Education
BS Computer Science, City University, 2023.
"""

ACADEMIC_CV = """Dr Sara Ahmed
sara.ahmed@university.edu.pk
Education
PhD Computer Science, University of the Punjab, 2020.
Publications
Paper on retrieval systems, 2022.
Teaching
Lecturer, Computer Science department, 2021 - Present.
Research
Information retrieval and natural language processing.
"""

NOVEL_TEXT = """The old house stood at the end of the lane, and every evening
Mariam walked past its broken gate wondering who had lived there before
the rains came. Her grandmother told stories of a merchant who buried
his silver under the neem tree, and of the night the river changed its
course and took the lower fields with it. Nobody in the village agreed
on what really happened that winter.
"""

BILL_TEXT = """Electricity Bill
Consumer number 1234567890
Billing month December 2026
Units consumed 245
Amount payable Rs 8,450
Due date 28 December 2026
Pay at any bank branch or through mobile banking. Late payment surcharge
applies after the due date. For complaints call the helpline.
"""

ARTICLE_TEXT = """Why cities are planting more trees
Urban forests cool streets, clean the air and give birds a home. City
councils across the region announced new planting drives this spring,
saying shade can lower summer temperatures on busy roads. Residents
welcomed the plan but asked who will water the young trees in July.
"""


def test_cv_check_accepts_real_cv_variants():
    from app.cv_check import cv_score, is_cv

    for text in (CV_A, MINIMAL_CV, ACADEMIC_CV):
        assert is_cv(text), cv_score(text)


def test_cv_check_rejects_non_cv_documents():
    from app.cv_check import cv_score, is_cv

    for text in (NOVEL_TEXT, BILL_TEXT, ARTICLE_TEXT):
        assert not is_cv(text), cv_score(text)


def test_upload_rejects_non_cv_with_clean_error():
    client = make_client()
    response = upload(client, name="bill.txt", text=BILL_TEXT)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "not_a_cv"


def test_upload_accepts_minimal_cv():
    client = make_client()
    assert upload(client, text=MINIMAL_CV).status_code == 201


def _pdf_with_pages(page_count):
    from pypdf import PdfWriter

    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_pdf_page_limit_five_pass_six_reject():
    from app.extraction import UploadError, extract_pages

    # Blank pages pass the page gate then fail as scanned; the point
    # is 5 pages is not rejected for page count, 6 is.
    try:
        extract_pages("pdf", _pdf_with_pages(5), max_pdf_pages=5)
        raise AssertionError("blank pdf should fail as scanned")
    except UploadError as exc:
        assert exc.code == "scanned_pdf_no_text"
    try:
        extract_pages("pdf", _pdf_with_pages(6), max_pdf_pages=5)
        raise AssertionError("6 page pdf should be rejected")
    except UploadError as exc:
        assert exc.code == "too_many_pages"


def test_text_page_estimate_limit():
    from app.extraction import UploadError, extract_pages

    pages = extract_pages("txt", (MINIMAL_CV + "x" * 14000).encode(),
                          max_pdf_pages=5)
    assert len(pages) <= 5
    try:
        extract_pages("txt", ("x" * 16000).encode(), max_pdf_pages=5)
        raise AssertionError("overlong text should be rejected")
    except UploadError as exc:
        assert exc.code == "too_many_pages"


def test_cors_preflight_allows_github_pages():
    client = make_client()
    r = client.options(
        "/ask",
        headers={
            "Origin": "https://moeez-ul-islam.github.io",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == \
        "https://moeez-ul-islam.github.io"


def test_extractive_answer_starts_at_sentence_boundary():
    # Regression live 2026-12-17: answer began mid-word from chunk overlap.
    from app.llm import extractive_answer
    from app.models import Chunk, ScoredChunk

    chunk = Chunk(
        id="c9", document_id="d", chunk_index=0, section_title="Projects",
        page_number=1,
        text=("ta is not verified, it is marked unknown instead of guessed. "
              "AI Operations Control Plane uses an n8n workflow with human "
              "approval. It researches leads and writes drafts. "
              "HireLens screens candidates with code counted scores."))
    hit = ScoredChunk(chunk=chunk, relevance=0.9)
    answer = extractive_answer([hit], "Which project uses n8n?")
    assert "n8n workflow" in answer
    assert not answer.startswith("ta is")


def test_cover_letter_rejected_as_not_cv():
    from app.cv_check import is_cv

    letter = """Moeez Ul Islam
moeez@example.com | +92 320 6265234 | linkedin.com/in/moeez

Dear Hiring Manager,

I am writing to apply for the AI Engineer position. I hold a BS degree
from University of the Punjab and worked as a developer and engineer.
Thank you for considering my application.

Sincerely,
Moeez Ul Islam"""
    assert is_cv(letter) is False


def test_cover_letter_filename_and_greeting_rejected():
    from app.cv_check import is_cv

    text = ("Moeez Ul Islam moeez@example.com +92 320 6265234 "
            "BS degree University of the Punjab developer engineer "
            "Skills Python Django Projects HireLens")
    assert is_cv(text, "Moeez_Cover_Letter_MD_ACCESS.pdf") is False
    assert is_cv("Dear Team, " + text, "document.pdf") is False
    assert is_cv(text, "Moeez_CV.pdf") is True


# LangGraph corrective loop (Agentic RAG Step 2)

def _fake_hit(relevance):
    from app.models import Chunk, ScoredChunk
    chunk = Chunk(id="11111111-1111-1111-1111-111111111111",
                  document_id="d", chunk_index=0, section_title="Projects",
                  page_number=1,
                  text="HireLens job match score is counted by code.")
    hit = ScoredChunk(chunk=chunk)
    hit.relevance = relevance
    return hit


def test_agent_rewrites_then_answers(monkeypatch):
    from app import agent as agent_mod
    from app.config import Settings

    calls = []

    def fake_search(repo, embedder, doc_id, query):
        calls.append(query)
        # First query weak, rewritten query strong.
        return [_fake_hit(0.10 if len(calls) == 1 else 0.60)]

    monkeypatch.setattr(agent_mod, "hybrid_search", fake_search)

    class FakeLLM:
        def rewrite(self, question):
            return "HireLens job match score counted code"

        def answer(self, question, hits):
            return f"Counted by code. [{hits[0].chunk.id}]"

    graph = agent_mod.build_agent(None, None, FakeLLM(), Settings())
    result = agent_mod.run_agent(
        graph, "d", "How does HireLens calculate the job match score?")
    assert result["loops"] == 1
    assert result["mode"] == "groq"
    assert result["citations"]
    assert "Counted by code" in result["answer"]


def test_agent_refuses_after_max_loops_without_citation(monkeypatch):
    from app import agent as agent_mod
    from app.config import Settings

    monkeypatch.setattr(
        agent_mod, "hybrid_search",
        lambda repo, embedder, doc_id, query: [_fake_hit(0.05)])

    class FakeLLM:
        def rewrite(self, question):
            return "passport number"

        def answer(self, question, hits):  # must never be called
            raise AssertionError("answer called below threshold")

    graph = agent_mod.build_agent(None, None, FakeLLM(), Settings())
    result = agent_mod.run_agent(graph, "d", "What is his passport number?")
    assert result["loops"] == 2
    assert result["answer"] == REFUSAL
    assert result["citations"] == []


def test_agent_strips_citation_from_llm_refusal(monkeypatch):
    # Eval failure 2026-12-17: salary refusal carried a citation id.
    from app import agent as agent_mod
    from app.config import Settings

    monkeypatch.setattr(
        agent_mod, "hybrid_search",
        lambda repo, embedder, doc_id, query: [_fake_hit(0.60)])

    class FakeLLM:
        def rewrite(self, question):
            return question

        def answer(self, question, hits):
            return f"{REFUSAL} [{hits[0].chunk.id}]"

    graph = agent_mod.build_agent(None, None, FakeLLM(), Settings())
    result = agent_mod.run_agent(graph, "d", "What was his exact salary?")
    assert result["answer"] == REFUSAL
    assert result["citations"] == []
    assert result["mode"] == "refused"


def test_numbered_citations_mapped_to_chunk_ids():
    from app.llm import map_numbered_citations
    hit = _fake_hit(0.6)
    out = map_numbered_citations("Counted by code [1].", [hit])
    assert hit.chunk.id in out
    assert map_numbered_citations("Bad [9].", [hit]) == "Bad [9]."


def test_fuzzy_citation_repaired_but_fake_stays_invalid():
    from app.llm import map_fuzzy_citations, validate_citations
    hit = _fake_hit(0.6)
    mistyped = "[11111111-9999-9999-9999-999999999999]"
    out = map_fuzzy_citations(f"Counted by code {mistyped}.", [hit])
    assert validate_citations(out, [hit]) == [hit.chunk.id]
    fake = "[22222222-2222-2222-2222-222222222222]"
    out2 = map_fuzzy_citations(f"Made up {fake}.", [hit])
    assert validate_citations(out2, [hit]) is None


def test_agent_extractive_fallback_on_invalid_citation(monkeypatch):
    from app import agent as agent_mod
    from app.config import Settings

    monkeypatch.setattr(
        agent_mod, "hybrid_search",
        lambda repo, embedder, doc_id, query: [_fake_hit(0.60)])

    class FakeLLM:
        def rewrite(self, question):
            return question

        def answer(self, question, hits, reminder=""):
            return ("The HireLens job match score is counted by code "
                    "from skills and experience, not guessed by a model.")

    graph = agent_mod.build_agent(None, None, FakeLLM(), Settings())
    result = agent_mod.run_agent(
        graph, "d", "How does HireLens calculate the job match score?")
    assert result["mode"] == "extractive_fallback_invalid_citation"
    assert result["citations"]
    assert "counted by code" in result["answer"]


# Model routing (2026-12-17): simple -> small, complex -> big

def test_router_simple_factual_question():
    from app.llm import route_question
    route, reason = route_question("What degree does he have?",
                                   [_fake_hit(0.6)])
    assert route == "simple"
    assert reason == "simple_factual"


def test_router_complex_wording_and_length():
    from app.llm import route_question
    hit = [_fake_hit(0.6)]
    assert route_question("Compare HireLens and Resume Bot", hit)[0] == "complex"
    assert route_question("How does HireLens calculate the score?", hit)[0] == "complex"
    assert route_question("Explain his deployment flow", hit)[0] == "complex"
    assert route_question("HireLens vs Resume Bot?", hit)[0] == "complex"
    long_q = "What projects has he built using Python and Django and " \
             "Next.js and PostgreSQL and Docker and GitHub Actions?"
    assert len(long_q) > 90
    assert route_question(long_q, hit) == ("complex", "long_question")


def test_router_rewrite_loop_and_close_hits_are_complex():
    from app.llm import route_question
    assert route_question("What degree?", [_fake_hit(0.6)],
                          loops=1) == ("complex", "rewrite_loop_needed")
    hits = [_fake_hit(r) for r in (0.60, 0.58, 0.55, 0.50)]
    assert route_question("What degree?", hits) == ("complex",
                                                    "many_close_hits")
    spread = [_fake_hit(r) for r in (0.90, 0.60, 0.40, 0.30)]
    assert route_question("What degree?", spread)[0] == "simple"


def test_groq_client_routes_models_and_rewrite_is_small():
    from app.llm import GroqClient
    client = GroqClient("k", "openai/gpt-oss-120b",
                        small_model="openai/gpt-oss-20b")
    assert client.model_for("simple") == "openai/gpt-oss-20b"
    assert client.model_for("complex") == "openai/gpt-oss-120b"
    seen = []
    client._chat = lambda messages, model=None: seen.append(model) or "kw"
    client.rewrite("How does HireLens calculate the score?")
    assert seen == ["openai/gpt-oss-20b"]


def test_agent_reports_model_route(monkeypatch):
    from app import agent as agent_mod
    from app.config import Settings

    monkeypatch.setattr(
        agent_mod, "hybrid_search",
        lambda repo, embedder, doc_id, query: [_fake_hit(0.60)])
    routes = []

    class FakeLLM:
        def model_for(self, route):
            return "small-x" if route == "simple" else "big-x"

        def rewrite(self, question):
            return question

        def answer(self, question, hits, reminder="", model_route="complex"):
            routes.append(model_route)
            return f"Counted by code. [{hits[0].chunk.id}]"

    graph = agent_mod.build_agent(None, None, FakeLLM(), Settings())
    simple = agent_mod.run_agent(graph, "d", "What degree does he have?")
    assert simple["model_route"] == "simple"
    assert simple["model_used"] == "small-x"
    complex_ = agent_mod.run_agent(
        graph, "d", "Compare HireLens and Resume Bot in detail")
    assert complex_["model_route"] == "complex"
    assert complex_["model_used"] == "big-x"
    assert routes == ["simple", "complex"]


# MCP read-only server

def _mcp_client():
    repo, embedder = _repo_with_two_docs()
    settings = Settings(embedding_backend="hash", mcp_document_id="doc-a")
    app = create_app(settings=settings, repository=repo, embedder=embedder)
    return TestClient(app)


def _mcp(client, method, params=None, request_id=1):
    return client.post("/mcp", json={
        "jsonrpc": "2.0", "id": request_id, "method": method,
        "params": params or {}})


def test_mcp_initialize_and_tools_list_only_ask_cv():
    client = _mcp_client()
    init = _mcp(client, "initialize",
                {"protocolVersion": "2025-03-26",
                 "capabilities": {}, "clientInfo": {"name": "test"}}).json()
    assert init["result"]["protocolVersion"] == "2025-03-26"
    assert init["result"]["serverInfo"]["name"] == "resume-bot"
    tools = _mcp(client, "tools/list").json()["result"]["tools"]
    assert [t["name"] for t in tools] == ["ask_cv"]
    assert tools[0]["annotations"]["readOnlyHint"] is True
    assert tools[0]["inputSchema"]["required"] == ["question"]


def test_mcp_ask_cv_answers_with_citation():
    client = _mcp_client()
    data = _mcp(client, "tools/call", {
        "name": "ask_cv",
        "arguments": {"question": "What Django and PostgreSQL "
                                  "experience does he have?"}}).json()
    result = data["result"]
    assert result["isError"] is False
    structured = result["structuredContent"]
    assert structured["answer"] != REFUSAL
    assert structured["citations"]
    assert structured["citations"][0]["section_title"]
    assert structured["citations"][0]["page_number"] == 1
    assert "confidence" in structured and "model_used" in structured


def test_mcp_ask_cv_unanswerable_exact_refusal():
    client = _mcp_client()
    data = _mcp(client, "tools/call", {
        "name": "ask_cv",
        "arguments": {"question": "What is the capital city of "
                                  "France and its population?"}}).json()
    structured = data["result"]["structuredContent"]
    assert structured["answer"] == REFUSAL
    assert structured["citations"] == []


def test_mcp_no_write_tools_and_input_cap():
    client = _mcp_client()
    for name in ("upload_cv", "delete_document", "ask", ""):
        data = _mcp(client, "tools/call",
                    {"name": name, "arguments": {}}).json()
        assert data["error"]["code"] == -32602
    data = _mcp(client, "tools/call", {
        "name": "ask_cv",
        "arguments": {"question": "x" * 1001}}).json()
    assert data["error"]["code"] == -32602
    assert client.get("/mcp").status_code == 405
    note = client.post("/mcp", json={
        "jsonrpc": "2.0", "method": "notifications/initialized"})
    assert note.status_code == 202
