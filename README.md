# n8n-rag-poc

PoC de un asistente que responde preguntas sobre PDFs usando **RAG** (Retrieval-Augmented
Generation): ChromaDB como base vectorial, la API de Claude como LLM, una API REST en
FastAPI y un flujo de **n8n** que orquesta todo.

## Estado

- [x] Etapa 1: ingesta de PDFs a ChromaDB y búsqueda semántica
- [ ] Etapa 2: endpoint `/ask` en FastAPI que llama a Claude con los fragmentos recuperados
- [ ] Etapa 3: flujo de n8n (webhook → API → respuesta) con Docker Compose

## Cómo funciona la etapa 1

1. `rag.ingest` lee cada PDF página por página (`pypdf`).
2. Parte el texto en fragmentos de 1000 caracteres con 200 de solapamiento, para que una
   idea cortada al final de un fragmento aparezca completa en el siguiente.
3. Guarda cada fragmento en ChromaDB con su origen (archivo y página). Chroma calcula el
   *embedding* (un vector que representa el significado del texto) con un modelo local.
4. `rag.search` convierte la pregunta en un vector y devuelve los fragmentos más cercanos.

## Uso

Requiere [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp tus_archivos.pdf docs/
uv run python -m rag.ingest docs/
uv run python -m rag.search "¿cuántos días de vacaciones tengo?"
uv run pytest
```
