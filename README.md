# n8n-rag-poc

PoC de un asistente que responde preguntas sobre PDFs usando **RAG** (Retrieval-Augmented
Generation): ChromaDB como base vectorial, la API de Claude como LLM, una API REST en
FastAPI y un flujo de **n8n** que orquesta todo.

## Estado

- [x] Etapa 1: ingesta de PDFs a ChromaDB y búsqueda semántica
- [x] Etapa 2: endpoint `/ask` en FastAPI que llama a Claude con los fragmentos recuperados
- [ ] Etapa 3: evaluación con preguntas de referencia y métricas (calidad, latencia, costo)
- [ ] Etapa 4: flujo de n8n (webhook → API → respuesta) con Docker Compose

## Cómo funciona la etapa 1

1. `rag.ingest` lee cada PDF página por página (`pypdf`).
2. Parte el texto en fragmentos de 1000 caracteres con 200 de solapamiento, para que una
   idea cortada al final de un fragmento aparezca completa en el siguiente.
3. Guarda cada fragmento en ChromaDB con su origen (archivo y página). Chroma calcula el
   *embedding* (un vector que representa el significado del texto) con un modelo local.
4. `rag.search` convierte la pregunta en un vector y devuelve los fragmentos más cercanos.

## Cómo funciona la etapa 2

1. `POST /ask` recibe la pregunta y busca los `k` fragmentos más cercanos (etapa 1).
2. `rag.answer` los numera en el prompt (`<fragmento n="1" fuente=... pagina=...>`) y le pide a
   Claude que responda **solo** con esa información, citando `[n]`, y que diga
   "No encontré esa información en los documentos." si no alcanza. El prompt aclara que el texto
   de los documentos son datos, no instrucciones (defensa básica contra *prompt injection*).
3. La respuesta trae el texto, las fuentes (archivo y página), el modelo, los tokens usados y la
   latencia: la base para medir calidad y costo en la etapa 3.

Sin `ANTHROPIC_API_KEY` la API funciona igual en "modo sin LLM" (devuelve los fragmentos), así
se puede probar todo el circuito gratis.

## Uso

Requiere [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp tus_archivos.pdf docs/
uv run python -m rag.ingest docs/
uv run python -m rag.search "¿cuántos días de vacaciones tengo?"
uv run pytest

cp .env.example .env               # y completá ANTHROPIC_API_KEY (opcional)
uv run uvicorn rag.api:app --reload
# docs interactivas: http://127.0.0.1:8000/docs
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json"      -d '{"question": "¿cuántos días de vacaciones tengo?"}'
```
