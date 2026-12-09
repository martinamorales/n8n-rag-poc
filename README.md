# n8n-rag-poc

Proof of concept of an assistant that answers questions about PDFs using **RAG**
(Retrieval-Augmented Generation): ChromaDB as the vector store, an LLM (Gemini or Claude,
interchangeable), a FastAPI REST API and an **n8n** workflow that orchestrates everything. It
includes an evaluation set to measure search and answer quality, and every improvement was
chosen by measuring it.

The demo documents are public Argentine documents in Spanish, so questions, answers and the
prompt are in Spanish.

## Status

- [x] Stage 1: PDF ingestion into ChromaDB and semantic search
- [x] Stage 2: `/ask` endpoint in FastAPI that answers with an LLM and cites its sources
- [x] Stage 3: evaluation with reference questions (search and answers)
- [x] Stage 4: n8n workflow (webhook → API → answer) with Docker Compose

## Evaluation results

28 questions about 3 public documents ([`eval/questions.jsonl`](eval/questions.jsonl)):
22 with the page where the answer is, and 6 whose answer is **not** in the documents (to
check that the system says "I don't know" instead of making something up).

**Search** (k = 4 chunks):

| Version | hit@4 | hit@1 | MRR |
|---|---|---|---|
| Chroma's default embeddings (`all-MiniLM-L6-v2`, English), 1000-character chunks | 0.636 | 0.318 | 0.466 |
| + multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) | 0.773 | 0.545 | 0.633 |
| + laws split by article | **0.818** | **0.636** | **0.720** |

**Answers** (`gemini-3.5-flash-lite`, free tier):

| Version | Correct | Cites the right page | Says "not found" when it isn't there | Latency p50 / p95 |
|---|---|---|---|---|
| 1000-character chunks | 68% (15/22) | 64% | 100% (6/6) | 0.81 s / 1.20 s |
| Laws split by article | **82% (18/22)** | **77%** | **100% (6/6)** | 0.76 s / 0.96 s |

- *hit@4*: the chunk with the answer is among the 4 retrieved; *hit@1*: it comes first;
  *MRR*: mean of 1/position.
- **No wrong answers:** every failure is "I couldn't find that information". The system fails
  on the safe side.
- **Why split by article:** with a cut every 1000 characters, article 34 of Law 24,240 was
  split in two: one chunk said "within TEN (10) calendar days" without saying of what. The
  model, correctly, did not answer. Split by article (repeating the heading in long
  articles), the answer comes out right. It also sends 13% fewer tokens.
- With 22 questions, each question is worth 4.5 points: these are clear signals, not fine
  measurements. LLM answers can vary slightly between runs.
- Still open: 4 questions remain unanswered (c01, c08, v03, v04). Ideas: hybrid search
  (keywords + embeddings), and the tables in the vaccination guide, which `pypdf` extracts
  poorly.

## Demo documents

`uv run python -m rag.download` downloads them from their official sites and verifies them
with SHA-256:

- Constitution of the Argentine Nation (Library of Congress, 2023)
- Law 24,240 on Consumer Protection, updated text (InfoLEG, 2020)
- Quick guide to catching up on vaccination schedules (Ministry of Health, 2024)

The PDFs are not committed to the repo. If a site publishes a different version, the download
fails instead of silently changing the results.

## How it works

**Stage 1 (search).** `rag.ingest` reads each PDF (`pypdf`). If it is a law, it splits it by
article, even when an article crosses a page; otherwise into 1000-character chunks with 200
characters of overlap per page. It stores each chunk in ChromaDB with its file and page. The
*embedding* (a vector that represents the meaning of the text) is computed by a local
multilingual model with `fastembed` (ONNX, no GPU). `rag.search` turns the question into a
vector and returns the closest chunks.

**Stage 2 (answer).** `POST /ask` retrieves the `k` closest chunks and `rag.answer` numbers
them in the prompt (`<fragmento n="1" fuente=... pagina=...>`). It asks the LLM to answer
**only** from that information, citing `[n]`, and to reply "No encontré esa información en
los documentos." ("I couldn't find that information in the documents.") when it isn't enough.
The prompt states that document text is data, not instructions (a basic defense against
*prompt injection*). The response includes the text, sources, model, tokens and latency.

The LLM is chosen by the available key: Gemini (`GEMINI_API_KEY`, has a free tier) or Claude
(`ANTHROPIC_API_KEY`); `RAG_LLM` forces one. Any class with a `complete(system, user)` method
works, so switching providers doesn't touch the rest of the code. With no key at all it runs
in "no-LLM mode" (returns the chunks). On free-tier limits (429) or overload (503), it retries
with increasing waits.

**Stage 3 (evaluation).** `rag.evaluate` measures search (hit@k, hit@1, MRR) and answers:
accuracy against the expected facts, whether the citation points to the right page,
abstentions on unanswerable questions, p50/p95 latency, tokens and estimated cost.

**Stage 4 (orchestration).** Docker Compose starts the API and n8n, each in its own container.
The workflow [`n8n/preguntar.json`](n8n/preguntar.json) has two entry points, a **webhook**
(so another system can ask and get JSON back) and a **web chat**, which share the API call:

```
webhook ─┐                                    ┌─> JSON: answer, sources, tokens, latency
         ├─> API /ask ─> builds the response ─┤
chat ────┘                                    └─> text with the sources at the bottom
```

If the answer is not in the documents, the workflow shows no sources. Both containers have a
healthcheck: n8n waits until the API has loaded the embedding model. Ports are published only
on `127.0.0.1`, because neither the webhook nor the chat requires authentication.

## Usage

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m rag.download            # downloads the demo PDFs into docs/
uv run python -m rag.ingest docs/        # builds the index (first run downloads the model, ~220 MB)
uv run python -m rag.search "¿cuántos senadores tiene cada provincia?"
uv run pytest

cp .env.example .env                     # and fill in GEMINI_API_KEY (free at aistudio.google.com)
uv run python -m rag.evaluate            # or --retrieval-only, without an LLM
uv run uvicorn rag.api:app --reload
# interactive docs: http://127.0.0.1:8000/docs
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "¿cuántos días tengo para devolver una compra online?"}'
```

The example questions ask how many senators each province has, and how many days you have
to return an online purchase.

### With Docker and n8n

With the index already built (`rag.download` and `rag.ingest`, above) and `.env` filled in:

```bash
docker compose up -d --build --wait      # first run is slow: pulls images and the model
docker compose exec n8n n8n import:workflow --input=/workflows/preguntar.json
docker compose exec n8n n8n publish:workflow --id=ragPreguntar0001
docker compose restart n8n               # so it picks up the published workflow

curl -X POST http://localhost:5678/webhook/preguntar -H "Content-Type: application/json" \
     -d '{"question": "¿cuántos días tengo para devolver una compra online?"}'
```

- Chat: <http://localhost:5678/webhook/6f1c2a10-1002-4a00-9000-000000000002/chat>
- n8n editor: <http://localhost:5678> (the first time it asks you to create a local user)
- In Git Bash (Windows), prefix `import:workflow` with `MSYS_NO_PATHCONV=1`.
- `docker compose down` stops everything and keeps the data.
