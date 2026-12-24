# Project R — PubMed RAG Assistant

A domain-specific Retrieval-Augmented Generation (RAG) chatbot for exploring PubMed
literature. Project R runs a local Hugging Face language model, retrieves relevant
article passages from Qdrant, reranks them with BM25, and streams evidence-grounded
answers with clickable PubMed citations through a clean Flask web interface.

The repository includes the full path from data collection to inference: PubMed
scrapers, a MongoDB-backed article store, a batch feature pipeline (cleaning,
chunking, embedding, indexing), a retrieval and generation pipeline, and a polished
chat UI.

> **Note:** The bundled sample data and scraper examples focus on muscle hypertrophy
> research. The retrieval and chat infrastructure is not limited to that topic — it
> answers questions over whatever article corpus you index.

---

## Project Overview

Project R is organized around two pipelines that share the same embedding and vector
store components:

1. **Feature (ingestion) pipeline** — loads articles from MongoDB, cleans text, splits
   them into chunks, embeds them with `sentence-transformers/all-MiniLM-L6-v2`, and
   upserts the vectors and metadata into Qdrant.
2. **Inference pipeline** — takes a user question, optionally filters by a PubMed ID
   (PMID), expands the query into alternative phrasings, searches Qdrant in parallel,
   deduplicates and reranks results, builds a prompt with the retrieved context and
   conversation history, and generates a response.

The web app wraps the inference pipeline with streaming responses (Server-Sent
Events), source citations, health reporting, and per-session conversation memory
stored in Qdrant.

---

## Features

- **Conversational RAG over PubMed articles** with grounded answers and source citations
- **Token streaming** over Server-Sent Events (`POST /chat/stream`)
- **Query expansion** — generates alternative phrasings with the LLM to improve recall
- **PMID-aware filtering** — include `PMID 12345678` in a question to restrict
  retrieval to that article
- **Parallel retrieval** — searches Qdrant concurrently for each expanded query
- **Deduplication and BM25 reranking** of retrieved chunks (`rank_bm25`)
- **Per-session conversation memory** stored in a Qdrant `conversation_history`
  collection, with retrieval of relevant previous turns
- **Local LLM inference** with automatic device selection (`cuda` → `mps` → `cpu`),
  Hugging Face chat templates, and `TextIteratorStreamer` token streaming
- **Mock mode** (`RAG_MOCK=true`) for running and testing the full retrieval/UI path
  without loading a language model
- **Model pre-warming** in a background thread so the first request is faster
- **Web interface** with:
  - Collapsible retrieved-source cards with title, PMID, snippet, and PubMed links
  - Lightweight Markdown rendering (bold, inline code, code blocks, bullet lists)
  - Copy-answer button, quick-start question cards, and sidebar prompt shortcuts
  - Live backend/Qdrant status indicator and active model/device pill
  - "Clear Session Memory" action and responsive mobile sidebar
- **Data tooling** — PubMed metadata scraper, PMC full-text extractor, MongoDB ODM,
  and JSON/CSV load-export helpers
- **Deployment-ready** — multi-stage CPU-only Docker build, non-root runtime,
  healthcheck, Gunicorn configuration, Docker Compose stack, and a Jenkins pipeline
  for building and pushing images to AWS ECR

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Web / Serving** | Python 3.11, Flask 3, Gunicorn, Server-Sent Events |
| **LLM inference** | PyTorch, Hugging Face Transformers, Accelerate, `TextIteratorStreamer` |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, COSINE distance) |
| **Vector search** | Qdrant (`qdrant-client`) |
| **Reranking** | `rank_bm25` (BM25Okapi) |
| **Article storage** | MongoDB (`pymongo`) |
| **Data models / config** | Pydantic v2, python-dotenv, tenacity |
| **Scraping** | requests, BeautifulSoup4 |
| **Dev / tooling** | Poetry, ruff, pytest, pre-commit |
| **DevOps** | Docker (multi-stage), Docker Compose, Jenkins, AWS ECR |

**Default models**

- LLM: `LiquidAI/LFM2-1.2B` (`RAG_MODEL_NAME`)
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (`RAG_EMBEDDING_MODEL`)

---

## Architecture

```text
                     ┌──────────────────────────────┐
                     │      Browser (index.html)    │
                     │  Chat UI · SSE · Sources     │
                     └──────────────┬───────────────┘
                                    │ HTTP / SSE
                     ┌──────────────▼───────────────┐
                     │     Flask app (app.py)       │
                     │ /  /chat  /chat/stream  /end │
                     │ /health                      │
                     └──────────────┬───────────────┘
                                    │
                     ┌──────────────▼───────────────┐
                     │   EnhancedRAGChat            │
                     │  (example_usage.py)          │
                     │  session memory + chat API   │
                     └──────────────┬───────────────┘
                                    │
            ┌───────────────────────┴────────────────────────┐
            │                                                │
┌───────────▼────────────────┐               ┌───────────────▼─────────────┐
│ ConversationManager        │               │ RAGInferencePipeline        │
│ Qdrant conversation_history│               │ (pipelines/rag_inference)   │
│ filtered by session_id     │               │                             │
└────────────────────────────┘               └───────────────┬─────────────┘
                                                             │
                                           ┌─────────────────▼─────────────────┐
                                           │ ContextRetriever (llm/rag)        │
                                           │ SelfQuery → QueryExpansion →      │
                                           │ EmbeddingService → parallel       │
                                           │ Qdrant search → dedupe → Reranker │
                                           └─────────────────┬─────────────────┘
                                                             │
                         ┌───────────────────────────────────┼───────────────────────┐
                         │                                   │                       │
              ┌──────────▼─────────┐             ┌───────────▼────────┐    ┌─────────▼────────┐
              │  Qdrant            │             │  EmbeddingService  │    │  LLMClient       │
              │  article_chunks    │             │  MiniLM-L6-v2      │    │  HF CausalLM     │
              │  conversation_hist │             └────────────────────┘    │  + streamer      │
              └──────────▲─────────┘                                       └──────────────────┘
                         │
         ┌───────────────┴──────────────────────────────────────────┐
         │              RAGFeaturePipeline (offline)                │
         │  MongoDB articles → clean → chunk → embed → upsert       │
         └───────────────▲──────────────────────────────────────────┘
                         │
              ┌──────────┴───────────┐
              │  MongoDB `articles`  │
              │  (ODM: Article)      │
              └──────────▲───────────┘
                         │
         ┌───────────────┴────────────────────┐
         │  Data scripts (data/)              │
         │  PubMed metadata/full-text scrape  │
         │  JSON/CSV → MongoDB loaders        │
         └────────────────────────────────────┘
```

**Request lifecycle (`POST /chat/stream`)**

1. Flask assigns/reuses a UUID `session_id` stored in the signed session cookie.
2. The pipeline loads relevant prior turns for that session from Qdrant.
3. `SelfQuery` extracts an optional PMID from the question (regex-based).
4. `QueryExpansion` asks the LLM for alternative phrasings
   (`RAG_EXPAND_QUERIES`, default `3`; disabled/duplicated in mock mode or when `<= 1`).
5. The original query and expansions are batch-embedded once; the original embedding
   is reused when already computed.
6. Each query is searched against Qdrant `article_chunks` in parallel (top `k * 3`,
   optional PMID filter); results are deduplicated by chunk text.
7. `Reranker` scores chunks with BM25 against the query and keeps the top `k` (3).
8. A prompt is built from the retrieved chunks and conversation context, then
   `LLMClient.stream_completion` yields tokens via a background generation thread.
9. SSE events are emitted: `meta`, `sources`, `token` (repeated), `done` (or `error`).
10. After the full answer is assembled, the query/response pair is stored in Qdrant
    under the session ID.

---

## Project Structure

```text
project_r/
├── app.py                          # Flask app: UI, chat API, SSE streaming, health
├── example_usage.py                # CLI + EnhancedRAGChat + ConversationManager
├── templates/
│   └── index.html                  # Single-page chat UI (HTML/CSS/JS)
├── pipelines/
│   ├── rag_feature_pipeline.py     # MongoDB → clean → chunk → embed → Qdrant
│   └── rag_inference_pipeline.py   # Retrieval + prompt construction + generation
├── llm/
│   ├── domain/
│   │   └── query.py                # Pydantic Query / EmbeddedQuery models
│   ├── llm_api/
│   │   └── client.py               # Hugging Face LLM loading, completion, streaming
│   ├── embedding/
│   │   └── service.py              # SentenceTransformer wrapper + chunk embedder
│   ├── vector_store/
│   │   └── qdrant_client.py        # Qdrant wrapper + ArticleVectorMapper
│   ├── rag/
│   │   ├── base.py                 # Abstract RAGStep / PromptTemplateFactory
│   │   ├── self_query.py           # PMID extraction
│   │   ├── query_expansion.py      # LLM-based query rephrasing
│   │   ├── retriever.py            # End-to-end retrieval orchestration
│   │   └── reranking.py            # BM25 reranker
│   ├── cleaning/
│   │   └── handlers.py             # Text cleaning (URLs, ASCII, whitespace)
│   ├── chunking/
│   │   └── handlers.py             # Sentence-aware chunking (~1000 chars)
│   └── odm/
│       ├── mongo_client.py         # Lazy MongoDB client/database helpers
│       ├── base.py                 # Pydantic BaseDocument CRUD helpers
│       └── article.py              # Article document model
├── data/
│   ├── metadata_extracted.py       # PubMed search/metadata/PMC link scraper
│   ├── data_extractor.py           # Extract article body text to CSV/JSON
│   └── data_loading.py             # Load/export articles via MongoDB ODM
├── tests/
│   └── __init__.py                 # Placeholder (no automated test suite yet)
├── test_complete.py                # Manual script: self-query PMID flow
├── test_connection.py              # Manual script: MongoDB connectivity
├── test_query.py                   # Manual script: Query model sanity check
├── Dockerfile                      # Multi-stage CPU-only production image
├── Dockerfile.jenkins              # Jenkins agent image with Docker CLI
├── docker-compose.yml              # MongoDB + Qdrant + app stack
├── Jenkinsfile                     # Build image and push to AWS ECR
├── requirements.txt                # Runtime Python dependencies
├── pyproject.toml / poetry.lock    # Poetry metadata and locked dependencies
└── .env                            # Local environment configuration (not committed)
```

---

## Installation

### Prerequisites

- **Docker path (recommended):** Docker Engine with Docker Compose
- **Local path:** Python 3.11 (`>=3.11,<3.12`), plus running MongoDB and Qdrant
  instances (or start just those services with Docker Compose)
- Sufficient RAM/disk for the LLM (`LiquidAI/LFM2-1.2B`) and embedding model;
  CPU-only execution works but is slower

### Option 1 — Docker Compose (recommended)

1. Create a `.env` file in the repository root:

   ```dotenv
   MONGODB_URI=mongodb://admin:secret@localhost:27017/
   MONGODB_DB=article_warehouse
   TOKENIZERS_PARALLELISM=false
   APP_SECRET_KEY=replace-with-a-random-secret
   ```

   `docker-compose.yml` overrides `QDRANT_HOST`, `QDRANT_PORT`, and `MONGODB_URI`
   for the `app` container to use the Compose service names.

2. Build and start the stack:

   ```bash
   docker compose up --build
   ```

   This starts:
   - MongoDB on `localhost:27017` (user `admin` / password `secret`)
   - Qdrant on `localhost:6333`
   - The Flask app on `http://localhost:5000`

3. The Docker image installs CPU-only PyTorch and pre-warms the model at startup.
   First launch downloads model weights into the `hf_cache` volume and may take time.

> **Populating the knowledge base:** Compose starts empty databases. The app will
> run without indexed articles, but answers will be ungrounded until you load
> articles and run the feature pipeline (see *Preparing the Article Corpus* below).

### Option 2 — Local development

1. Clone the repository and create a virtual environment:

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```

2. Install PyTorch (CPU wheel shown; choose the build appropriate for your platform):

   ```bash
   pip install --upgrade pip
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```

   > `requirements.txt` intentionally omits PyTorch because the Dockerfile installs
   > the CPU-only wheel separately. `pyproject.toml` lists `torch>=2.2.2` for Poetry
   > users (`poetry install` with Python 3.11 is an alternative).

3. Install the remaining dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start MongoDB and Qdrant (e.g. only the backing services via Compose):

   ```bash
   docker compose up -d mongodb qdrant
   ```

5. Create `.env` (see the example above). For local runs, `QDRANT_HOST=localhost`
   and `QDRANT_PORT=6333` are the defaults; point `MONGODB_URI` at your MongoDB.

---

## Usage

### Run the web application

```bash
python app.py
```

Then open `http://127.0.0.1:5000`.

Production-style command (matches the container entrypoint):

```bash
gunicorn --bind 0.0.0.0:5000 --workers 1 --threads 4 --worker-class gthread \
  --timeout 300 --graceful-timeout 30 --keep-alive 5 app:app
```

### Run the CLI

Single query:

```bash
python example_usage.py --query "What role does mTOR signaling play in muscle hypertrophy?"
```

Interactive multi-turn session:

```bash
python example_usage.py --interactive
```

Mock mode (no LLM download/inference; returns a canned response):

```bash
python example_usage.py --mock --query "What is muscle hypertrophy?"
```

Optional CLI flags: `--model`, `--embedding_model`, `--trust_remote_code`.

### Preparing the Article Corpus

The feature pipeline expects articles in MongoDB (`article_warehouse` database,
`articles` collection) with `pmid`, `title`, `authors`, `url`, and `content`,
and writes embedded chunks to the Qdrant `article_chunks` collection.

Typical sequence (run from the repository root; scripts currently use sample
filenames/hard-coded paths, so adjust them for your dataset):

```bash
# 1. Scrape PubMed search metadata (writes pubmed_articles.json/csv by default)
python data/metadata_extracted.py

# 2. Extract full-text/abstract content from article records
python data/data_extractor.py

# 3. Load article records into MongoDB
python data/data_loading.py

# 4. Clean, chunk, embed and index into Qdrant
python pipelines/rag_feature_pipeline.py
```

> `RAGFeaturePipeline` assumes a 384-dimensional embedding model
> (`sentence-transformers/all-MiniLM-L6-v2`) and recreates the `article_chunks`
> collection before uploading.

### API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Serves the chat interface |
| `GET` | `/health` | JSON readiness: `status`, `qdrant_connected`, `model_loaded`, `device`, `model`, `mock` |
| `POST` | `/chat` | Non-streaming JSON chat. Body: `{"message": "..."}` → `{response, sources, session_id}` |
| `POST` | `/chat/stream` | Streaming chat via SSE. Body: `{"message": "..."}`; emits `meta`, `sources`, `token`, `done` / `error` events |
| `POST` | `/end` | Clears the current session's conversation memory |

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `MONGODB_URI` | `mongodb://localhost:27017/` | MongoDB connection string |
| `MONGODB_DB` | `article_warehouse` | MongoDB database name |
| `QDRANT_HOST` | `localhost` | Qdrant host |
| `QDRANT_PORT` | `6333` | Qdrant port |
| `FLASK_HOST` | `127.0.0.1` | Flask bind host |
| `FLASK_PORT` | `5000` | Flask bind port |
| `FLASK_DEBUG` | `false` | Enable Flask debug mode |
| `APP_SECRET_KEY` | `dev-secret-key` | Flask session signing secret (set in production) |
| `RAG_MOCK` | `false` | Skip LLM loading and return mock responses |
| `RAG_MODEL_NAME` | `LiquidAI/LFM2-1.2B` | Hugging Face causal LM |
| `RAG_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `RAG_DEVICE` | auto-detect | Force device (`cpu`, `cuda`, `mps`) |
| `RAG_EMBEDDING_DEVICE` | falls back to `RAG_DEVICE` | Device for the embedding model |
| `RAG_TRUST_REMOTE_CODE` | `false` | Pass `trust_remote_code` to Transformers |
| `RAG_PREWARM` | `true` | Preload models in a background thread at startup |
| `RAG_EXPAND_QUERIES` | `3` | Number of query variants to retrieve with |
| `RAG_MAX_NEW_TOKENS` | `512` | Max tokens per generated answer |
| `TOKENIZERS_PARALLELISM` | `false` (in Docker/LLM client) | Avoid tokenizer thread warnings |

### CI/CD

- `Dockerfile` — two-stage build: installs CPU-only PyTorch and requirements into a
  virtualenv, verifies imports, then copies the app into a minimal non-root runtime
  image with a `/health` healthcheck.
- `Jenkinsfile` — builds the Docker image, tags it `${BUILD_ID}` and `latest`,
  logs in to AWS ECR, and pushes both tags. ECS deployment and cleanup stages are
  present but commented out.
- `Dockerfile.jenkins` — Jenkins LTS agent image with Docker CLI, Compose, Poetry,
  and required Jenkins plugins.

---

## Screenshots

Screenshots are not committed yet. Suggested additions (place images under
`docs/screenshots/`):

| View | Suggested file |
|---|---|
| Main chat interface and welcome screen | `docs/screenshots/chat.png` |
| Streaming answer with retrieved PubMed sources | `docs/screenshots/sources.png` |
| Session cleared / fresh conversation state | `docs/screenshots/new-session.png` |

Example embed once added:

```markdown
![Project R chat interface](docs/screenshots/chat.png)
```

---

## Future Improvements

- **Automated test suite** — replace manual `test_*.py` scripts with pytest coverage
  for retrieval, reranking, API endpoints, and ingestion; `tests/` is currently empty.
- **Pipeline orchestration** — provide a single command/script for scraping → MongoDB
  → Qdrant ingestion and remove hard-coded sample filenames and paths in `data/` and
  `rag_feature_pipeline.py`.
- **Configurable indexing** — derive vector size from the embedding model, make the
  collection name configurable, and implement real chunk overlap (the constructor
  accepts `chunk_overlap` but chunking does not currently apply it).
- **Better PMID/semantic self-querying** — wire up the existing LLM prompt template
  in `SelfQuery` (or validate regex extraction) instead of regex-only matching.
- **Retrieval and generation tuning** — expose `k`, temperature, and reranker options
  via environment/config; add evaluation datasets and retrieval metrics.
- **Streaming concurrency** — avoid holding the global inference lock for the entire
  stream duration so multiple sessions can be served fairly, or move generation to a
  dedicated inference worker/queue.
- **Security and operations** — authentication, rate limiting, CSRF protection for
  session endpoints, structured logging/metrics, and stronger production defaults
  (e.g. require `APP_SECRET_KEY`).
- **Deployment automation** — complete the commented-out ECS deployment in the
  Jenkinsfile and add rollback/cleanup steps.
- **Data quality** — deduplicate articles on ingestion, track ingestion metadata, and
  support incremental re-indexing of new articles.
- **UI enhancements** — full Markdown rendering, conversation export, and persisted
  session history across browser reloads.
