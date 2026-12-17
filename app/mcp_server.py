"""Read-only MCP server for Resume Bot (2026-12-17).

Stateless streamable-HTTP style JSON-RPC endpoint at POST /mcp.
This is a minimal, honest implementation of the MCP protocol
(initialize, ping, tools/list, tools/call) rather than the official
Python SDK: the SDK's session manager needs an ASGI lifespan and
server-sent-event streaming, which fits Vercel serverless poorly,
while this endpoint is stateless, adds zero bundle size, and every
request is a plain JSON-RPC call that curl can verify.

Only one tool is exposed: ask_cv, read-only, answering from Moeez's
seeded permanent CV through the same LangGraph corrective loop,
citation validation and exact refusal as POST /ask. There are no
upload, delete or write tools.
"""
import json

from .agent import run_agent
from .llm import REFUSAL

SUPPORTED_PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL = "2025-03-26"
MAX_QUESTION_CHARS = 1000

ASK_CV_TOOL = {
    "name": "ask_cv",
    "description": (
        "Ask a question about Moeez Ul Islam's CV. Answers are "
        "grounded only in the CV text and carry citations with "
        "section title and page number. Questions the CV does not "
        f"answer return exactly: {REFUSAL}"
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "Question about the CV, max 1000 characters.",
                "maxLength": MAX_QUESTION_CHARS,
            }
        },
        "required": ["question"],
        "additionalProperties": False,
    },
    "annotations": {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
}


def _result(request_id, result):
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _error(request_id, code, message):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": code, "message": message}}


def _tool_error(request_id, message):
    # Tool-level failure: MCP returns it as a result with isError,
    # not as a JSON-RPC protocol error.
    return _result(request_id, {
        "content": [{"type": "text", "text": message}],
        "isError": True,
    })


def handle_mcp_message(message, *, agent, repository, document_id):
    """Handle one JSON-RPC message. Returns a dict, or None for
    notifications (which get HTTP 202 with no body)."""
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return _error(None, -32600, "Invalid Request")
    method = message.get("method")
    request_id = message.get("id")
    params = message.get("params") or {}

    if isinstance(method, str) and method.startswith("notifications/"):
        return None

    if method == "initialize":
        requested = params.get("protocolVersion")
        version = requested if requested in SUPPORTED_PROTOCOLS \
            else DEFAULT_PROTOCOL
        return _result(request_id, {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "resume-bot", "version": "1.0.0"},
            "instructions": (
                "Read-only. Use ask_cv to ask about Moeez Ul Islam's "
                "CV. Answers cite CV sections and pages. Unsupported "
                f"questions return exactly: {REFUSAL}"
            ),
        })

    if method == "ping":
        return _result(request_id, {})

    if method == "tools/list":
        return _result(request_id, {"tools": [ASK_CV_TOOL]})

    if method == "tools/call":
        if params.get("name") != "ask_cv":
            return _error(request_id, -32602,
                          f"Unknown tool: {params.get('name')}")
        arguments = params.get("arguments") or {}
        question = arguments.get("question")
        if not isinstance(question, str) or not question.strip():
            return _error(request_id, -32602,
                          "question is required and must be a string")
        if len(question) > MAX_QUESTION_CHARS:
            return _error(request_id, -32602,
                          f"question exceeds {MAX_QUESTION_CHARS} characters")
        if repository.get_document(document_id) is None:
            return _tool_error(request_id, "CV document is unavailable.")
        try:
            outcome = run_agent(agent, document_id, question.strip())
        except Exception:
            import traceback
            traceback.print_exc()
            return _tool_error(request_id,
                               "Answer service is unavailable.")
        citations = [{
            "section_title": c["section_title"],
            "page_number": c["page_number"],
            "text": c["text"],
        } for c in outcome.get("citations", [])]
        structured = {
            "answer": outcome["answer"],
            "citations": citations,
            "confidence": outcome["confidence"],
            "mode": outcome["mode"],
            "model_used": outcome.get("model_used"),
            "model_route": outcome.get("model_route"),
            "retrieval_loops": outcome.get("loops", 0),
        }
        text = outcome["answer"]
        if citations:
            sources = "; ".join(
                f"{c['section_title']} page {c['page_number']}"
                for c in citations)
            text = f"{text}\n\nSources: {sources}"
        return _result(request_id, {
            "content": [{"type": "text", "text": text}],
            "structuredContent": structured,
            "isError": False,
        })

    return _error(request_id, -32601, f"Method not found: {method}")


def parse_mcp_body(raw: bytes):
    """Return (messages, error_response). Accepts one JSON-RPC object
    or a batch list, so simple clients and curl both work."""
    try:
        payload = json.loads(raw or b"{}")
    except (ValueError, UnicodeDecodeError):
        return None, _error(None, -32700, "Parse error")
    if isinstance(payload, list):
        if not payload:
            return None, _error(None, -32600, "Invalid Request")
        return payload, None
    return [payload], None
