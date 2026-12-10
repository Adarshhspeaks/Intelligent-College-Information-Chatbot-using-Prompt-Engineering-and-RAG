"""
backend/main.py - FastAPI Application Server
--------------------------------------------
Provides RESTful API endpoints for the College Information Chatbot:
1. GET  /health   -> Health check and system readiness probe.
2. POST /chat     -> Accepts {question, version}, runs the RAG pipeline,
                     returns {answer, sources, latency, version}.
3. GET  /versions -> Returns metadata about available prompt versions.
4. Mounts built React frontend static files from frontend/dist.

Rate limiting: Simple in-memory sliding-window limiter (6 req/min per IP)
protects the free-tier Gemini API quota (15 req/min project-wide).
CORS: Configured strictly for local development environments.
"""

import sys
import time
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List, Optional
from collections import defaultdict
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.rag import answer, init_rag_pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load SentenceTransformer, ChromaDB, and LLM ONCE at startup
    init_rag_pipeline()
    yield


app = FastAPI(
    title="Intelligent College Information Chatbot API",
    description="RAG-powered conversational assistant with Prompt Engineering (v1, v2, v3, v4)",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS strictly for localhost development environments
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==============================================================================
# In-Memory Per-IP Rate Limiter (6 requests per minute)
# ==============================================================================
RATE_LIMIT_PER_MINUTE = 6
RATE_LIMIT_WINDOW_SECONDS = 60
_ip_request_timestamps: defaultdict = defaultdict(list)


def check_rate_limit(client_ip: str):
    """
    In-memory per-IP sliding window rate limiter.
    Limits each client IP to 6 requests/min to protect the project-wide free-tier Gemini quota (15 req/min).
    """
    now = time.time()
    cutoff = now - RATE_LIMIT_WINDOW_SECONDS
    timestamps = [t for t in _ip_request_timestamps[client_ip] if t > cutoff]

    if len(timestamps) >= RATE_LIMIT_PER_MINUTE:
        _ip_request_timestamps[client_ip] = timestamps
        raise HTTPException(
            status_code=429,
            detail="Too many requests, please wait a minute."
        )

    timestamps.append(now)
    _ip_request_timestamps[client_ip] = timestamps


# ==============================================================================
# Request & Response Schemas
# ==============================================================================

class HistoryMessage(BaseModel):
    role: str = Field(..., description="'user' or 'assistant'")
    content: str = Field(..., max_length=1000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=300, description="College query from user (max 300 chars)")
    version: Optional[str] = Field("v3", description="Prompt version: 'v1', 'v2', 'v3', or 'v4'")
    history: List[HistoryMessage] = Field(default_factory=list, max_length=10, description="Recent conversation turns")


class SourceItem(BaseModel):
    source: str = Field(..., description="URL or source path")
    title: str = Field(..., description="Page or document title")
    score: float = Field(..., description="Cosine similarity score (0 to 1)")


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceItem]
    latency: float
    version: str
    question: str
    llm_calls: Optional[int] = None
    retries: Optional[int] = None
    top_score: Optional[float] = None


# ==============================================================================
# API Endpoints
# ==============================================================================

@app.get("/health", summary="Health check probe")
def health_check():
    """
    Returns the operational status of the service,
    checking if ChromaDB storage and embedding models can be accessed.
    """
    chroma_status = "unknown"
    try:
        from retrieve import _col
        chunk_count = _col.count()
        chroma_status = (
            f"connected (collection 'college' present, {chunk_count} chunks)"
            if chunk_count > 0
            else "connected (collection 'college' empty)"
        )
    except Exception as e:
        chroma_status = f"unavailable: {e}"

    return {
        "status": "healthy",
        "service": "college-rag-backend",
        "chroma_status": chroma_status,
        "default_version": "v3",
    }


@app.get("/versions", summary="Get prompt versions metadata")
def get_prompt_versions():
    """
    Returns human-readable descriptions of the prompt engineering strategies.
    Used by the frontend to render badges and tooltips.
    """
    return [
        {
            "id": "v3",
            "name": "v3 Grounded RAG (Strict Guardrails)",
            "description": "Default production grounded assistant. Answers ONLY from context, refuses off-topic, outputs URL source.",
            "grounded": True,
        },
        {
            "id": "v4",
            "name": "v4 Agentic RAG (LangGraph)",
            "description": "StateGraph multi-step agent: query classification & rewrite in one call, conditional retrieval grading, query reformulation retry, and fallback.",
            "grounded": True,
        },
        {
            "id": "v2",
            "name": "v2 Few-Shot RAG (Context + 3 Examples)",
            "description": "Retrieves top 8 chunks and uses in-context learning examples (fees, eligibility, dates).",
            "grounded": True,
        },
        {
            "id": "v1",
            "name": "v1 Zero-Shot (No Context)",
            "description": "Baseline LLM answering directly from internal training weights without RAG retrieval.",
            "grounded": False,
        },
    ]


@app.post("/chat", response_model=ChatResponse, summary="Submit a question to the chatbot")
def chat_endpoint(payload: ChatRequest, request: Request):
    """
    Primary chat endpoint.
    Retrieves relevant college chunks, applies the selected prompt template,
    queries the LLM, and returns the grounded answer with sources and latency.
    """
    # Identify client IP (respecting X-Forwarded-For when deployed behind a proxy / HF Spaces)
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        client_ip = forwarded.split(",")[0].strip()
    else:
        client_ip = request.client.host if request.client else "unknown"

    # Enforce in-memory per-IP rate limit
    check_rate_limit(client_ip)

    q = payload.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if len(q) > 300:
        raise HTTPException(
            status_code=400,
            detail="Question is too long (maximum 300 characters allowed)."
        )

    v = (payload.version or "v3").strip().lower()
    if v not in {"v1", "v2", "v3", "v4"}:
        v = "v3"

    try:
        history_dicts = [{"role": m.role, "content": m.content} for m in payload.history[-6:]]
        result = answer(question=q, version=v, history=history_dicts)
        return ChatResponse(
            answer=result["answer"],
            sources=[SourceItem(**s) for s in result["sources"]],
            latency=result["latency"],
            version=result["version"],
            question=result["question"],
            llm_calls=result.get("llm_calls"),
            retries=result.get("retries"),
            top_score=result.get("top_score"),
        )
    except Exception as e:
        print(f"[Chat Error] Exception during /chat processing: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while generating the answer: {str(e)}"
        )


# ==============================================================================
# Static Files Mount for Frontend (Mounted AFTER all API routes)
# ==============================================================================
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")


if __name__ == "__main__":
    import os
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    print(f"Starting College RAG FastAPI server on port {port} ...")
    uvicorn.run("backend.main:app", host="0.0.0.0", port=port)

