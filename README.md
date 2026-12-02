# n8n-rag-poc

PoC de un asistente que responde preguntas sobre PDFs usando **RAG** (Retrieval-Augmented
Generation): ChromaDB como base vectorial, la API de Claude como LLM, una API REST en
FastAPI y un flujo de **n8n** que orquesta todo. Incluye un set de evaluación para medir la
calidad de la búsqueda y de las respuestas.

## Estado

- [x] Etapa 1: ingesta de PDFs a ChromaDB y búsqueda semántica
- [x] Etapa 2: endpoint `/ask` en FastAPI que llama a Claude con los fragmentos recuperados
- [ ] Etapa 3: evaluación con preguntas de referencia — búsqueda medida; falta correr la
      evaluación de respuestas con Claude
- [ ] Etapa 4: flujo de n8n (webhook → API → respuesta) con Docker Compose

## Resultados de la evaluación

28 preguntas sobre 3 documentos públicos ([`eval/questions.jsonl`](eval/questions.jsonl)):
22 con la página donde está la respuesta y 6 cuya respuesta **no** está en los documentos
(para medir si el sistema dice "no sé" en vez de inventar).

Búsqueda (k = 4 fragmentos):

| Modelo de embeddings | hit@4 | hit@1 | MRR |
|---|---|---|---|
| `all-MiniLM-L6-v2` (el de Chroma, entrenado en inglés) | 0,636 (14/22) | 0,318 | 0,466 |
| `paraphrase-multilingual-MiniLM-L12-v2` (multilingüe) | **0,773 (17/22)** | **0,545** | **0,633** |

- *hit@4*: proporción de preguntas en que el fragmento con la respuesta está entre los 4
  recuperados. *hit@1*: está primero. *MRR*: promedio de 1/posición.
- El modelo multilingüe es el predeterminado desde esta medición. Con 22 preguntas la
  diferencia son 3 preguntas: es una señal clara pero no una medición fina.
- Todavía falla en 5 preguntas (c04, c06, c08, v04, v05): próximos pasos posibles son
  búsqueda híbrida (palabras clave + embeddings) y partir el texto por artículo.

## Documentos de demo

`uv run python -m rag.download` baja de sus sitios oficiales y verifica con SHA-256:

- Constitución de la Nación Argentina (Biblioteca del Congreso, 2023)
- Ley 24.240 de Defensa del Consumidor, texto actualizado (InfoLEG, 2020)
- Guía rápida para el recupero de esquemas de vacunación (Ministerio de Salud, 2024)

Los PDFs no se suben al repo. Si un sitio publica otra versión, la descarga falla en vez de
cambiar los resultados sin avisar.

## Cómo funciona

**Etapa 1 (búsqueda).** `rag.ingest` lee cada PDF página por página (`pypdf`), parte el texto
en fragmentos de 1000 caracteres con 200 de solapamiento y los guarda en ChromaDB con su
archivo y página. El *embedding* (un vector que representa el significado del texto) lo
calcula un modelo local con `fastembed` (ONNX, sin GPU). `rag.search` convierte la pregunta en
un vector y devuelve los fragmentos más cercanos.

**Etapa 2 (respuesta).** `POST /ask` busca los `k` fragmentos más cercanos y `rag.answer` los
numera en el prompt (`<fragmento n="1" fuente=... pagina=...>`). Le pide a Claude que responda
**solo** con esa información, citando `[n]`, y que diga "No encontré esa información en los
documentos." si no alcanza. El prompt aclara que el texto de los documentos son datos, no
instrucciones (defensa básica contra *prompt injection*). La respuesta trae el texto, las
fuentes, el modelo, los tokens y la latencia. Sin `ANTHROPIC_API_KEY` funciona en "modo sin
LLM" (devuelve los fragmentos), así se puede probar todo el circuito gratis.

**Etapa 3 (evaluación).** `rag.evaluate` mide la búsqueda (hit@k, hit@1, MRR) y, con API key,
las respuestas: exactitud contra los datos esperados, si la cita apunta a la página correcta,
abstenciones en las preguntas sin respuesta, latencia p50/p95, tokens y costo estimado.

## Uso

Requiere [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m rag.download            # baja los PDFs de demo a docs/
uv run python -m rag.ingest docs/        # indexa (la primera vez baja el modelo, ~220 MB)
uv run python -m rag.search "¿cuántos senadores tiene cada provincia?"
uv run python -m rag.evaluate --retrieval-only
uv run pytest

cp .env.example .env                     # y completá ANTHROPIC_API_KEY (opcional)
uv run uvicorn rag.api:app --reload
# docs interactivas: http://127.0.0.1:8000/docs
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "¿cuántos días tengo para devolver una compra online?"}'
```
