# Resume Bot Phase 1 Backend

FastAPI backend for the Resume Bot RAG product. Phase 1 only.
Backend API, PostgreSQL with pgvector, hybrid vector plus keyword
search merged by reciprocal rank fusion, grounded answers with
citations, refusal below threshold before any LLM call.

This is local code. It is not deployed and not live.
The public GitHub Pages demo is untouched and still uses browser
TF-IDF retrieval with no backend, no database and no live LLM.

## Honest modes

Storage: with `DATABASE_URL` set, PostgreSQL plus pgvector.
Without it, in-memory dev storage that loses data on restart.
Health endpoint reports `storage_mode` so the mode is never hidden.

Embeddings, three backends via `EMBEDDING_BACKEND`:
- `fastembed`: ONNX export of all-MiniLM-L6-v2, 384 dims, no torch.
  This is the Vercel deploy embedder. Model cache defaults to
  `/tmp/fastembed_cache` because Vercel filesystem is read-only
  except /tmp; override with `FASTEMBED_CACHE_PATH`.
- `sentence`: sentence-transformers all-MiniLM-L6-v2 with CPU torch,
  local only. PyTorch alone is 858 MB, over the Vercel 500 MB
  Python bundle limit, so it never ships to Vercel.
- `hash`: deterministic hashing embedder, dev and tests only.
  It is not semantic quality.
Health reports `embedding_backend` truthfully for whichever runs.
Compared 2026-12-17 on sample CV chunks and paraphrased questions:
fastembed and sentence-transformers vectors had cosine 1.0000 per
text and identical section scores. Same model, same quality.

Answers: Groq at temperature 0 only when `GROQ_API_KEY` is set.
Without a key, an extractive grounded fallback returns the best
chunk text. Response `mode` field labels which path answered.

## Run locally

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt pytest
.venv/bin/uvicorn app.main:app --reload --port 8000
```

Then open http://localhost:8000/docs for the API.

## Tests

```bash
.venv/bin/python -m pytest tests -q
```

## API

- `GET /health` status, database check, storage, embedding and LLM modes
- `POST /documents` upload PDF, TXT or MD, max 4 MB (Vercel request
  body limit is 4.5 MB), max 5 pages. TXT/MD pages are estimated at
  about 3000 characters per page, so 15000 characters maximum.
  Documents that are clearly not a CV are rejected with code
  `not_a_cv`. Uploaded CVs auto-expire after 24 hours; the response
  carries `expires_at`. A permanent document (Moeez's own CV,
  `is_permanent`) never expires.
- `GET /documents/{id}` document metadata
- `DELETE /documents/{id}` delete document and chunks
- `POST /ask` body `document_id` and `question`, returns answer,
  citations with section and page, confidence, mode,
  retrieved chunk IDs and response time

Unsupported questions return exactly `This is not in the CV.`
Scanned PDFs return a clear error. OCR is not supported yet.

## CV check on upload

Heuristic signal score, lenient threshold 4, no single signal
required. Signals: email 2, phone 1, LinkedIn/GitHub 1, section
headings (work experience 3, experience/education/skills/projects 2,
summary/objective and others 1 to 2), degree or university words 1,
date range 1, two or more job title words 1. Measured 2026-12-17:
standard CV 8, minimal one-page CV 8, academic CV 10, novel text 0,
electricity bill 1, random article 0. Real CVs pass with margin;
clearly non-CV documents are rejected as `not_a_cv`.

## Production setup notes

1. Create a Neon PostgreSQL database and apply `schema.sql`.
2. Set `DATABASE_URL` in the host secret store. Set `NEON_HTTP=1` if the host blocks outbound TCP 5432; that uses Neon serverless HTTPS SQL transport with the same schema and queries.
3. Vercel Hobby deploy prep is in place, not deployed:
   `api/index.py` entrypoint, `vercel.json` rewrite,
   `.vercelignore`, and `requirements-vercel.txt` without torch.
   Measured deploy dependency size 266 MB site-packages, under the
   500 MB Python bundle limit. fastembed model files (about 87 MB)
   download to /tmp on first request, so the first upload or
   question after a cold start is slow. Set env vars in Vercel:
   `DATABASE_URL`, `NEON_HTTP=1`, `GROQ_API_KEY` (fresh key, server
   secret only), `GROQ_MODEL=openai/gpt-oss-120b`,
   `GROQ_MODEL_SMALL=openai/gpt-oss-20b` (model routing: simple
   questions and rewrites use the small model, complex questions
   use the big model; response carries `model_used` and
   `model_route`),
   `EMBEDDING_BACKEND=fastembed`.
4. Set a fresh `GROQ_API_KEY` as a server secret only.
   Never put it in frontend code, git or chat.
5. Check free tier limits and card gates before choosing a host.
   Free hosts can sleep, so the first request can be slow.
6. Retention decided: uploaded CVs auto-expire after 24 hours.
   Cleanup is opportunistic on health, upload and ask traffic
   (serverless has no cron in Phase 1), permanent documents are
   exempt. Phase 1 has no login, so document IDs are random and
   unguessable, rate limit is per IP, and delete is available by
   document ID.
7. Expand `eval/questions.sample.json` to 50 questions and run
   `eval/run_eval.py` before switching any frontend to this backend.

## Out of scope in Phase 1

Login, multi user accounts, background upload queue, reranker,
OCR, payments, admin dashboard, UI changes.

## Verified status, 2026-12-17

Real Neon project ResumeBot smoke passed with real embeddings over
Neon HTTPS SQL transport: upload stored chunks, supported
paraphrased questions cited the correct section, unsupported
question refused exactly, delete cascade verified with counts back
to zero. Groq path tested 2026-12-17 with openai/gpt-oss-120b:
supported question answered in groq mode with valid citation,
unsupported question refused below threshold before any LLM call,
prompt injection question answered only the CV part with citation.
Two fixes from that test: explicit proxy and CA handling for httpx,
and normalizing fullwidth citation brackets the model sometimes
emits.

ONNX deploy prep added 2026-12-17, still not deployed: fastembed
embedder compared identical to sentence-transformers (cosine 1.0000
per text), upload limit 4 MB, page limit 5, CV check on upload,
24 hour retention with permanent exemption, retention columns
applied to the real Neon ResumeBot project and verified, Neon smoke
with fastembed passed (upload with expires_at, supported paraphrase
cited Experience, unsupported refused, non-CV rejected, delete,
counts back to 0). Unit tests 27 passed. Remaining for actual
deploy: create the Vercel project, enter secrets (fresh Groq key
and DATABASE_URL) through Vercel env settings, decide frontend
wiring, and seed Moeez's own CV as a permanent document.

## MCP server (read-only ask_cv)

Live endpoint: `POST https://resume-bot-backend-one.vercel.app/mcp`

Stateless JSON-RPC implementation of the MCP protocol
(`initialize`, `ping`, `tools/list`, `tools/call`), written directly
instead of using the official Python SDK: the SDK session manager
needs an ASGI lifespan and SSE streaming, which fits Vercel
serverless poorly. This endpoint adds zero bundle size, every
request is a plain JSON-RPC call, and `GET /mcp` returns 405
because no SSE stream is offered. Batch JSON-RPC arrays are also
accepted. Protocol versions 2025-06-18, 2025-03-26 and 2024-11-05
are negotiated.

One tool only, read-only:

- `ask_cv` with input `{"question": "..."}` (max 1000 characters).
  Answers come from Moeez's seeded permanent CV through the same
  LangGraph corrective loop, model routing, citation validation and
  exact refusal (`This is not in the CV.`) as `POST /ask`. The
  result carries `structuredContent` with `answer`, `citations`
  (section title, page number, text), `confidence`, `mode`,
  `model_used`, `model_route` and `retrieval_loops`, plus a text
  content block with sources. There are no upload, delete or write
  tools. Per-IP rate limit is 20 MCP requests per minute
  (`MCP_RATE_LIMIT_PER_MINUTE`), stricter than the general API
  because `ask_cv` spends Groq quota. The document answered from is
  `MCP_DOCUMENT_ID` (default: the seeded permanent CV).

Client config for MCP hosts that support remote streamable HTTP
servers (for example Cursor, or Claude Desktop through a remote
MCP connector):

```json
{
  "mcpServers": {
    "resume-bot": {
      "url": "https://resume-bot-backend-one.vercel.app/mcp"
    }
  }
}
```

Verify with curl:

```bash
curl -s https://resume-bot-backend-one.vercel.app/mcp \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'

curl -s https://resume-bot-backend-one.vercel.app/mcp \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"ask_cv","arguments":{"question":"What degree does he have?"}}}'
```

Honest limits: no authentication (the CV is public and the tool is
read-only), no SSE streaming or server-initiated messages, no
resources or prompts, only tools. Groq free-tier rate limits apply;
when Groq is unavailable the tool returns a tool error or a grounded
extractive fallback, labelled in `mode`.
