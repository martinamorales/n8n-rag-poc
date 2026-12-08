"""API REST del asistente.

Uso:
    uv run uvicorn rag.api:app --reload
    # documentación interactiva en http://127.0.0.1:8000/docs
"""

import os
from contextlib import asynccontextmanager
from functools import lru_cache

from dotenv import load_dotenv
from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from rag.answer import EchoLLM, answer, make_llm

load_dotenv()  # lee GEMINI_API_KEY / ANTHROPIC_API_KEY (y RAG_MODEL, si está) del archivo .env


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Con RAG_WARMUP=1 (en Docker) carga el modelo de embeddings antes de aceptar pedidos: el
    # healthcheck pasa recién cuando la API puede responder rápido.
    if os.environ.get("RAG_WARMUP") == "1":
        get_searcher()("warmup", 1)
    yield


app = FastAPI(title="RAG PoC", description="Preguntas sobre PDFs con fuentes citadas", lifespan=lifespan)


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
    """Gemini o Claude según la key disponible; si no hay ninguna, EchoLLM. Se crea una sola vez."""
    return make_llm()


def get_searcher():
    from rag.search import search  # import acá: los tests reemplazan la búsqueda

    return search


@app.get("/health")
def health(llm=Depends(get_llm)):
    return {"status": "ok", "llm": "sin-llm" if isinstance(llm, EchoLLM) else llm.model}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, llm=Depends(get_llm), searcher=Depends(get_searcher)):
    hits = searcher(req.question, req.k)
    return answer(req.question, hits, llm)
