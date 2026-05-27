import uuid
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, Field

from src.embedder import load_vector_store
from src.retriever import retrieve
from src.generator import generate
from src.chat import ChatSession

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# App state (loaded once at startup)
# ---------------------------------------------------------------------------


class AppState:
    vector_store = None
    sessions: dict[str, ChatSession] = {}

state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load FAISS index on startup; clean up on shutdown."""
    logger.info("Loading FAISS vector store...")
    state.vector_store = load_vector_store()
    logger.info("Vector store ready.")
    yield
    logger.info("Shutting down.")

app = FastAPI(
    title="Dune: Imperium Rules Assistant API", 
    description="Ask any question about Dune: Imperium rules.",
    version="1.0",
    lifespan=lifespan)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000, description="The question to answer from the document store.")
    top_k: int = Field(default=4, ge=1, le=10, description="Number of chunks to retrieve.")
    use_self_consistency: bool = False


class SourceMetadata(BaseModel):
    filename:     Optional[str] = None
    source:       Optional[str] = None
    page:         Optional[int] = None
    chunk_index:  Optional[int] = None
    total_chunks: Optional[int] = None
    doc_type:     Optional[str] = None
    char_count:   Optional[int] = None
    section:      Optional[str] = None

    model_config = {"extra": "ignore"}


class QueryResponse(BaseModel):
    answer: str
    reasoning: str
    sources: list[SourceMetadata]
    self_consistency_score: Optional[float] = None


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)
    session_id: Optional[str] = None   # omit to start new session
    top_k: int = Field(default=4, ge=1, le=10)


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceMetadata]
    session_id: str
    history_length: int


# ---------------------------------------------------------------------------
# Dependency
# ---------------------------------------------------------------------------

def get_store():
    if state.vector_store is None:
        raise HTTPException(503, "Vector store not ready")
    return state.vector_store


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "sessions": len(state.sessions)}

@app.post("/query", response_model=QueryResponse)
async def single_query(req: QueryRequest, store=Depends(get_store)):
    scored = retrieve(req.query, store, req.top_k)
    result = generate(req.query, scored, req.use_self_consistency)
    return QueryResponse(**result)

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, store=Depends(get_store)):
    sid = req.session_id or str(uuid.uuid4())
    if sid not in state.sessions:
        state.sessions[sid] = ChatSession(store, sid, top_k=req.top_k)
    return ChatResponse(**state.sessions[sid].chat(req.query))

@app.delete("/chat/{sid}")
async def clear(sid: str):
    if sid not in state.sessions:
        raise HTTPException(404, "Session not found")
    state.sessions[sid].clear()
    return {"cleared": sid}

# uvicorn src.api:app --reload --port 8000
# Then visit: http://localhost:8000/docs