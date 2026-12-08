# n8n-rag-poc

PoC de un asistente que responde preguntas sobre PDFs usando **RAG** (Retrieval-Augmented
Generation): ChromaDB como base vectorial, un LLM (Gemini o Claude, intercambiables), una API
REST en FastAPI y un flujo de **n8n** que orquesta todo. Incluye un set de evaluación para
medir la calidad de la búsqueda y de las respuestas, y cada mejora se decidió midiendo.

## Estado

- [x] Etapa 1: ingesta de PDFs a ChromaDB y búsqueda semántica
- [x] Etapa 2: endpoint `/ask` en FastAPI que responde con un LLM citando las fuentes
- [x] Etapa 3: evaluación con preguntas de referencia (búsqueda y respuestas)
- [x] Etapa 4: flujo de n8n (webhook → API → respuesta) con Docker Compose

## Resultados de la evaluación

28 preguntas sobre 3 documentos públicos ([`eval/questions.jsonl`](eval/questions.jsonl)):
22 con la página donde está la respuesta y 6 cuya respuesta **no** está en los documentos
(para medir si el sistema dice "no sé" en vez de inventar).

**Búsqueda** (k = 4 fragmentos):

| Versión | hit@4 | hit@1 | MRR |
|---|---|---|---|
| Embeddings de Chroma (`all-MiniLM-L6-v2`, inglés), fragmentos de 1000 caracteres | 0,636 | 0,318 | 0,466 |
| + embeddings multilingües (`paraphrase-multilingual-MiniLM-L12-v2`) | 0,773 | 0,545 | 0,633 |
| + normas partidas por artículo | **0,818** | **0,636** | **0,720** |

**Respuestas** (`gemini-3.5-flash-lite`, plan gratis):

| Versión | Correctas | Cita la página correcta | Dice "no encontré" cuando no está | Latencia p50 / p95 |
|---|---|---|---|---|
| Fragmentos de 1000 caracteres | 68% (15/22) | 64% | 100% (6/6) | 0,81 s / 1,20 s |
| Normas partidas por artículo | **82% (18/22)** | **77%** | **100% (6/6)** | 0,76 s / 0,96 s |

- *hit@4*: el fragmento con la respuesta está entre los 4 recuperados; *hit@1*: está primero;
  *MRR*: promedio de 1/posición.
- **Ninguna respuesta incorrecta:** todas las fallas son "no encontré esa información". El
  sistema falla del lado seguro.
- **Por qué partir por artículo:** con cortes cada 1000 caracteres, el artículo 34 de la Ley
  24.240 quedaba partido: un fragmento decía "plazo de DIEZ (10) días corridos" sin decir de
  qué. El modelo, correctamente, no respondía. Partido por artículo (y repitiendo el título en
  los artículos largos), la respuesta sale bien. Además se envían 13% menos tokens.
- Con 22 preguntas cada pregunta es 4,5 puntos: son señales claras, no mediciones finas. Las
  respuestas del LLM pueden variar algo entre corridas.
- Pendientes: 4 preguntas siguen sin respuesta (c01, c08, v03, v04). Ideas: búsqueda híbrida
  (palabras clave + embeddings) y tablas de la guía de vacunación, que `pypdf` extrae mal.

## Documentos de demo

`uv run python -m rag.download` baja de sus sitios oficiales y verifica con SHA-256:

- Constitución de la Nación Argentina (Biblioteca del Congreso, 2023)
- Ley 24.240 de Defensa del Consumidor, texto actualizado (InfoLEG, 2020)
- Guía rápida para el recupero de esquemas de vacunación (Ministerio de Salud, 2024)

Los PDFs no se suben al repo. Si un sitio publica otra versión, la descarga falla en vez de
cambiar los resultados sin avisar.

## Cómo funciona

**Etapa 1 (búsqueda).** `rag.ingest` lee cada PDF (`pypdf`). Si es una norma, lo parte por
artículo aunque el artículo cruce de página; si no, en fragmentos de 1000 caracteres con 200
de solapamiento por página. Guarda cada fragmento en ChromaDB con su archivo y página. El
*embedding* (un vector que representa el significado del texto) lo calcula un modelo
multilingüe local con `fastembed` (ONNX, sin GPU). `rag.search` convierte la pregunta en un
vector y devuelve los fragmentos más cercanos.

**Etapa 2 (respuesta).** `POST /ask` busca los `k` fragmentos más cercanos y `rag.answer` los
numera en el prompt (`<fragmento n="1" fuente=... pagina=...>`). Le pide al LLM que responda
**solo** con esa información, citando `[n]`, y que diga "No encontré esa información en los
documentos." si no alcanza. El prompt aclara que el texto de los documentos son datos, no
instrucciones (defensa básica contra *prompt injection*). La respuesta trae el texto, las
fuentes, el modelo, los tokens y la latencia.

El LLM se elige según la key disponible: Gemini (`GEMINI_API_KEY`, tiene plan gratis) o
Claude (`ANTHROPIC_API_KEY`); `RAG_LLM` fuerza uno. Cualquier clase con un método
`complete(system, user)` sirve, así que cambiar de proveedor no toca el resto del código. Sin
ninguna key funciona en "modo sin LLM" (devuelve los fragmentos). Ante límites del plan gratis
(429) o saturación (503), reintenta con esperas crecientes.

**Etapa 3 (evaluación).** `rag.evaluate` mide la búsqueda (hit@k, hit@1, MRR) y las
respuestas: exactitud contra los datos esperados, si la cita apunta a la página correcta,
abstenciones en las preguntas sin respuesta, latencia p50/p95, tokens y costo estimado.

**Etapa 4 (orquestación).** Docker Compose levanta la API y n8n, cada uno en su contenedor. El
flujo [`n8n/preguntar.json`](n8n/preguntar.json) tiene dos entradas, un **webhook** (para que
otro sistema pregunte y reciba JSON) y un **chat web**, que comparten la llamada a la API:

```
webhook ─┐                                 ┌─> JSON: respuesta, fuentes, tokens, latencia
         ├─> API /ask ─> arma la respuesta ─┤
chat ────┘                                 └─> texto con las fuentes al pie
```

Si la respuesta no está en los documentos, el flujo no muestra fuentes. Los dos contenedores
tienen healthcheck: n8n espera a que la API haya cargado el modelo de embeddings. Los puertos
se publican solo en `127.0.0.1`, porque ni el webhook ni el chat piden autenticación.

## Uso

Requiere [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m rag.download            # baja los PDFs de demo a docs/
uv run python -m rag.ingest docs/        # indexa (la primera vez baja el modelo, ~220 MB)
uv run python -m rag.search "¿cuántos senadores tiene cada provincia?"
uv run pytest

cp .env.example .env                     # y completá GEMINI_API_KEY (gratis en aistudio.google.com)
uv run python -m rag.evaluate            # o --retrieval-only, sin LLM
uv run uvicorn rag.api:app --reload
# docs interactivas: http://127.0.0.1:8000/docs
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "¿cuántos días tengo para devolver una compra online?"}'
```

### Con Docker y n8n

Con el índice ya armado (`rag.download` y `rag.ingest`, arriba) y el `.env` completo:

```bash
docker compose up -d --build --wait      # la primera vez tarda: baja imágenes y el modelo
docker compose exec n8n n8n import:workflow --input=/workflows/preguntar.json
docker compose exec n8n n8n publish:workflow --id=ragPreguntar0001
docker compose restart n8n               # para que tome el flujo publicado

curl -X POST http://localhost:5678/webhook/preguntar -H "Content-Type: application/json"      -d '{"question": "¿cuántos días tengo para devolver una compra online?"}'
```

- Chat: <http://localhost:5678/webhook/6f1c2a10-1002-4a00-9000-000000000002/chat>
- Editor de n8n: <http://localhost:5678> (la primera vez pide crear un usuario local)
- En Git Bash (Windows), anteponé `MSYS_NO_PATHCONV=1` al `import:workflow`.
- `docker compose down` apaga todo y conserva los datos.
