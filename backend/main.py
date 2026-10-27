"""
backend/main.py - FastAPI Application Server
--------------------------------------------
Provides RESTful API endpoints for the College Information Chatbot:
1. GET  /health   -> Health check and system readiness probe.
2. POST /chat     -> Accepts {question, version}, runs the RAG pipeline,
                     returns {answer, sources, latency, version}.
3. GET  /versions -> Returns metadata about available prompt versions.

CORS is configured to allow requests from the React dev server (Vite).
"""

import sys
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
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
    description="RAG-powered conversational assistant with Prompt Engineering (v1, v2, v3)",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for frontend development server (Vite on 5173, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "*"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================================
# Request & Response Schemas
# ==============================================================================

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="College query from user")
    version: Optional[str] = Field("v4", description="Prompt version: 'v1', 'v2', 'v3', or 'v4'")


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
        import chromadb
        client = chromadb.PersistentClient(path="chroma_db")
        collections = client.list_collections()
        has_college = any(c.name == "college" for c in collections)
        chroma_status = "connected (collection 'college' present)" if has_college else "connected (collection 'college' empty)"
    except Exception as e:
        chroma_status = f"unavailable: {e}"

    return {
        "status": "healthy",
        "service": "college-rag-backend",
        "chroma_status": chroma_status,
        "default_version": "v4",
    }


@app.get("/versions", summary="Get prompt versions metadata")
def get_prompt_versions():
    """
    Returns human-readable descriptions of the prompt engineering strategies.
    Used by the frontend to render badges and tooltips.
    """
    return [
        {
            "id": "v4",
            "name": "v4 Agentic RAG (LangGraph)",
            "description": "StateGraph multi-step agent: query classification & rewrite in one call, conditional retrieval grading, query reformulation retry, and fallback.",
            "grounded": True,
        },
        {
            "id": "v3",
            "name": "v3 Grounded RAG (Strict Guardrails)",
            "description": "Official college assistant persona. Answers ONLY from context, refuses off-topic, outputs URL source.",
            "grounded": True,
        },
        {
            "id": "v2",
            "name": "v2 Few-Shot RAG (Context + 3 Examples)",
            "description": "Retrieves top 4 chunks and uses in-context learning examples (fees, eligibility, dates).",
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
def chat_endpoint(payload: ChatRequest):
    """
    Primary chat endpoint.
    Retrieves relevant college chunks, applies the selected prompt template,
    queries the LLM, and returns the grounded answer with sources and latency.
    """
    q = payload.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    v = (payload.version or "v4").strip().lower()
    if v not in {"v1", "v2", "v3", "v4"}:
        v = "v4"

    try:
        result = answer(question=q, version=v)
        return ChatResponse(
            answer=result["answer"],
            sources=[SourceItem(**s) for s in result["sources"]],
            latency=result["latency"],
            version=result["version"],
            question=result["question"],
        )
    except Exception as e:
        print(f"[Chat Error] Exception during /chat processing: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while generating the answer: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    print("Starting College RAG FastAPI server on http://127.0.0.1:8000 ...")
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
