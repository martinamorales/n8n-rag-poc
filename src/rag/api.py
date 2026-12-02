"""API REST del asistente.

Uso:
    uv run uvicorn rag.api:app --reload
    # documentación interactiva en http://127.0.0.1:8000/docs
"""

import os
from functools import lru_cache

from dotenv import load_dotenv
from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from rag.answer import ClaudeLLM, EchoLLM, answer

load_dotenv()  # lee ANTHROPIC_API_KEY (y RAG_MODEL, si está) del archivo .env

app = FastAPI(title="RAG PoC", description="Preguntas sobre PDFs con fuentes citadas")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=4, ge=1, le=20, description="cantidad de fragmentos a recuperar")


class Source(BaseModel):
    n: int
    source: str
    page: int
    distance: float


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    model: str | None
    input_tokens: int
    output_tokens: int
    latency_ms: float


@lru_cache
def get_llm():
    """Claude si hay API key; si no, EchoLLM. Se crea una sola vez."""
    return ClaudeLLM() if os.environ.get("ANTHROPIC_API_KEY") else EchoLLM()


def get_searcher():
    from rag.search import search  # import acá: los tests reemplazan la búsqueda

    return search


@app.get("/health")
def health(llm=Depends(get_llm)):
    return {"status": "ok", "llm": "claude" if isinstance(llm, ClaudeLLM) else "sin-llm"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, llm=Depends(get_llm), searcher=Depends(get_searcher)):
    hits = searcher(req.question, req.k)
    return answer(req.question, hits, llm)
