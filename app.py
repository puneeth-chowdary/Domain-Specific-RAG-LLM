import json
import logging
import os
import threading
import uuid
from typing import Optional

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request, session, stream_with_context

from example_usage import ConversationManager, EnhancedRAGChat
from llm.vector_store.qdrant_client import QdrantVectorStore

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("APP_SECRET_KEY", "dev-secret-key")
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

USE_MOCK = os.getenv("RAG_MOCK", "false").lower() == "true"
MODEL_NAME = os.getenv("RAG_MODEL_NAME", "LiquidAI/LFM2-1.2B")
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
TRUST_REMOTE_CODE = os.getenv("RAG_TRUST_REMOTE_CODE", "false").lower() == "true"
PREWARM = os.getenv("RAG_PREWARM", "true").lower() == "true"

_init_lock = threading.Lock()
_inference_lock = threading.Lock()
_chat_system: Optional[EnhancedRAGChat] = None


def get_chat_system() -> EnhancedRAGChat:
    """Thread-safe lazy initialization so imports and /health stay fast and reloader-safe."""
    global _chat_system
    if _chat_system is None:
        with _init_lock:
            if _chat_system is None:
                _chat_system = EnhancedRAGChat(
                    model_name=MODEL_NAME,
                    embedding_model=EMBEDDING_MODEL,
                    mock=USE_MOCK,
                    trust_remote_code=TRUST_REMOTE_CODE,
                )
    return _chat_system


def _prewarm_in_background() -> None:
    """Pre-load embedding and LLM weights in the background so first user query is fast."""
    try:
        get_chat_system()
        logging.info("Background model pre-warming complete.")
    except Exception as exc:
        logging.warning(f"Background pre-warming skipped/failed: {exc}")


if PREWARM:
    threading.Thread(target=_prewarm_in_background, daemon=True).start()


def _check_qdrant_connected() -> bool:
    try:
        store = (
            _chat_system.conversation_manager.vector_store
            if _chat_system is not None
            else QdrantVectorStore(timeout=2)
        )
        store.client.get_collections()
        return True
    except Exception:
        return False


def _format_sources(chunks: list[dict]) -> list[dict]:
    """Normalize retrieved Qdrant chunks into compact source objects for the UI."""
    formatted = []
    for chunk in chunks or []:
        pmid = str(chunk.get("pmid") or "").strip()
        url = chunk.get("url") or (f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "")
        content = (chunk.get("chunk_content") or "").strip()
        snippet = content[:240] + ("..." if len(content) > 240 else "")
        formatted.append(
            {
                "pmid": pmid,
                "title": chunk.get("title") or "Untitled Article",
                "authors": chunk.get("authors") or "",
                "url": url,
                "score": round(float(chunk["score"]), 3) if chunk.get("score") is not None else None,
                "snippet": snippet,
            }
        )
    return formatted


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.route("/")
def index():
    """Serve the main chat interface."""
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    """Return backend, model, and Qdrant readiness metadata for the UI."""
    qdrant_connected = _check_qdrant_connected()
    device = (
        _chat_system.rag_pipeline.llm_client.device
        if (_chat_system is not None and _chat_system.rag_pipeline.llm_client is not None)
        else ("mock" if USE_MOCK else "loading")
    )
    return jsonify(
        {
            "status": "ok" if qdrant_connected else "degraded",
            "qdrant_connected": qdrant_connected,
            "model_loaded": _chat_system is not None,
            "device": device,
            "model": MODEL_NAME,
            "mock": USE_MOCK,
        }
    )


@app.route("/chat", methods=["POST"])
def chat():
    """Process user messages (non-streaming JSON endpoint)."""
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()
    if not user_message:
        return jsonify({"error": "Message cannot be empty."}), 400

    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())

    session_id = session["session_id"]

    try:
        chat_sys = get_chat_system()
        with _inference_lock:
            assistant_response, raw_sources = chat_sys.chat_with_sources(
                user_message, session_id=session_id
            )
        return jsonify(
            {
                "response": assistant_response,
                "sources": _format_sources(raw_sources),
                "session_id": session_id,
            }
        )
    except Exception as exc:
        logging.exception("Error while generating chat response")
        return jsonify({"error": f"Failed to generate response: {exc}"}), 500


@app.route("/chat/stream", methods=["POST"])
def chat_stream():
    """Stream retrieved sources and generated tokens incrementally via SSE."""
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()
    if not user_message:
        return jsonify({"error": "Message cannot be empty."}), 400

    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())

    session_id = session["session_id"]

    def event_stream():
        yield _sse_event({"type": "meta", "session_id": session_id})
        try:
            chat_sys = get_chat_system()
            with _inference_lock:
                token_stream, raw_sources = chat_sys.stream_chat_with_sources(
                    user_message, session_id=session_id
                )
                yield _sse_event(
                    {"type": "sources", "sources": _format_sources(raw_sources)}
                )
                for token in token_stream:
                    yield _sse_event({"type": "token", "token": token})
            yield _sse_event({"type": "done"})
        except Exception as exc:
            logging.exception("Error while streaming chat response")
            yield _sse_event({"type": "error", "error": f"Failed to generate response: {exc}"})

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.route("/end", methods=["POST"])
def end_session():
    """Clear conversation memory."""
    session_id = session.get("session_id")
    try:
        if session_id:
            if _chat_system is not None:
                _chat_system.end_session(session_id=session_id)
            else:
                ConversationManager().clear_session_history(session_id)
            session.clear()
        return jsonify({"message": "Session cleared"})
    except Exception as exc:
        logging.exception("Error while clearing session")
        return jsonify({"error": f"Failed to clear session: {exc}"}), 500


if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(
        host=os.getenv("FLASK_HOST", "127.0.0.1"),
        port=int(os.getenv("FLASK_PORT", "5000")),
        debug=debug_mode,
        use_reloader=False,
    )
