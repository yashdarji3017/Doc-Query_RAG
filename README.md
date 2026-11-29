<h1 align="center">Grounded Documentation Q&A</h1>

<p align="center">
  A production-grade, enterprise <strong>Grounded Retrieval-Augmented Generation (RAG) System</strong> powered by
  <strong>FastAPI</strong>, <strong>ChromaDB</strong>, <strong>FastEmbed (BGE)</strong>, and <strong>Google Gemini</strong>,
  featuring polite robots-aware web scraping, deterministic content chunking, vector semantic retrieval, strict citation verification, and automated evaluation metrics.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-0.115+-009688.svg" alt="FastAPI">
  <img src="https://img.shields.io/badge/ChromaDB-1.5+-FF6F00.svg" alt="ChromaDB">
  <img src="https://img.shields.io/badge/FastEmbed-BGE--Small-7952B3.svg" alt="FastEmbed">
  <img src="https://img.shields.io/badge/Google_Gemini-3.1_Flash_Lite-4285F4.svg" alt="Google Gemini">
  <img src="https://img.shields.io/badge/Pydantic-v2-E92063.svg" alt="Pydantic">
  <img src="https://img.shields.io/badge/uv-Package_Manager-purple.svg" alt="uv">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
</p>

---

## Overview

**Grounded Documentation Q&A** is a documentation intelligence service built to accurately answer technical engineering queries using only verified passages extracted from targeted documentation URL sets.

The system enforces strict hallucination guardrails: the upstream Gemini language model is constrained via structured schema validation to formulate answers solely with verbatim quotes and verifiable evidence IDs from retrieved passages. If the evidence does not substantiate a claim or the question is out of scope, the system cleanly refuses with a standardized explanation and zero fabricated citations.

The platform is architected into four decoupled tiers:

- **FastAPI Gateway** — Asynchronous REST API serving `/ask`, `/health`, and Swagger interactive documentation with request ID tracking, structured response schemas, and standardized error envelopes.
- **Retrieval & Vector Storage Layer** — Vector search engine utilizing FastEmbed (`BAAI/bge-small-en-v1.5`) embeddings paired with ChromaDB vector collections, supporting cosine similarity queries and atomic index manifest staging.
- **Polite Ingestion Pipeline** — Robots.txt-compliant, rate-limited HTTP scraper featuring ETag/Last-Modified conditional caching, canonical URL deduplication, and structured HTML block extraction.
- **Evaluation & Benchmark Suite** — Automated test harness computing Rank-1/Rank-3 Hit rates, section-level precision, out-of-scope refusal accuracy, and infrastructure error metrics across labeled datasets.

---

## Design Choices & Justifications

### 1. Vector Database: ChromaDB
- **Choice:** ChromaDB (`chromadb==1.5.9`) with an in-process SQLite vector engine.
- **Why:** Zero external cloud dependencies, lightweight on disk, and rapid local iteration. To guarantee cross-platform reliability on Windows (where native PyO3 Rust extensions can encounter OS memory limits during in-process embedding writes), the store features a standalone SQLite Chroma client that strictly conforms to Chroma's official collection interface (`get_or_create_collection`, `add`, `query`, `delete_collection`), while allowing immediate connection to Chroma server instances via `DOCS_RAG_CHROMA_CLIENT=persistent` or `http`.

### 2. Embedding Model: FastEmbed (`BAAI/bge-small-en-v1.5`)
- **Choice:** BAAI BGE-Small English v1.5 executed locally via ONNX Runtime through FastEmbed.
- **Why:** 384-dimensional dense vectors delivering top-tier MTEB retrieval performance. Runs entirely on CPU with zero GPU requirement, zero external API costs, and low latency (under 15ms per chunk).

### 3. Language Model: Google Gemini (`gemini-3.1-flash-lite`)
- **Choice:** Google Gemini 3.1 Flash Lite via official `google-genai` SDK.
- **Why:** Exceptional reasoning speed, cost efficiency, and native support for strict JSON schema output contracts. Enforces unambiguous structured outputs without markdown formatting errors.

---

## Features

### 🔍 Polite Ingestion & Content Extraction
- Live robots.txt directive parsing and per-host rate limiting (0.3s delay) with transient retry backoff
- ETag and `If-Modified-Since` conditional caching to eliminate redundant network transfers
- Structural HTML sanitization retaining exact code snippets, tables, anchors, and heading paths
- Deterministic page hashing and fragment deduplication preventing redundant index entries

### ✂️ Semantic Chunking & Local Embeddings
- Structure-aware document chunking (300 target tokens, 450 max tokens) maintaining code integrity
- CPU-optimized local vector embeddings powered by FastEmbed (`BAAI/bge-small-en-v1.5`, 384 dimensions)
- Zero external vector embedding API dependencies or token fees
- Asymmetric query formatting (`Represent this sentence for searching relevant passages:`)

### 🛡️ Grounded Generation & Anti-Hallucination Guardrails
- Structured schema-enforced output generation via Google Gemini (`gemini-3.1-flash-lite`)
- Deterministic verification ensuring all generated claims bind directly to retrieved passage evidence IDs
- Verbatim quote validation against retrieved source text to eliminate fabricated information
- Deterministic refusal handling returning HTTP 200 with `refused: true` and empty source lists for ungrounded prompts

### 💾 Robust Multi-Backend Vector Store
- Strict conformance to the official ChromaDB Collection API specifications (`add`, `get`, `query`, `delete`)
- Native Windows support with standalone SQLite Chroma client avoiding compiled binding crashes
- Pluggable persistent ChromaDB client (`DOCS_RAG_CHROMA_CLIENT=persistent` or `http`)
- Atomic index manifests ensuring zero downtime or index corruption during rebuilds

### 📊 Comprehensive Evaluation Harness
- Automated test runner measuring retrieval Hit@1, Hit@3, and section-level matching accuracy
- Out-of-scope refusal accuracy validation distinguishing valid refusals from infrastructure timeouts
- Exportable machine-readable JSON evaluation reports with timestamped metrics

---

## Tech Stack

### AI & Language Models
| Technology | Purpose |
|---|---|
| Python 3.12+ | Core runtime environment |
| Google GenAI SDK | Interaction with Google Gemini API models |
| Gemini 3.1 Flash Lite | High-speed grounded reasoning and structured JSON synthesis |
| FastEmbed | Local ONNX-accelerated CPU embeddings (`BAAI/bge-small-en-v1.5`) |
| Pydantic v2 | Robust structured schema enforcement and input validation |

### Backend & Storage
| Technology | Purpose |
|---|---|
| FastAPI | Asynchronous REST API web framework |
| Uvicorn | High-performance ASGI web application server |
| ChromaDB | Vector database collection storage and similarity retrieval |
| HTTPX | Polite asynchronous/synchronous HTTP client with redirect tracking |
| BeautifulSoup4 | Clean HTML semantic structure and code block extraction |
| uv | Lightning-fast Python package management and virtual environment tool |

---

## Project Structure

```text
AM_Task/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── routes/              # FastAPI endpoint routers
│   │   │       ├── health.py        # System health and index status endpoint
│   │   │       └── qa.py            # Question answering endpoint (/ask)
│   │   ├── constants/               # Global artifact file paths & thresholds
│   │   ├── core/                    # Core application infrastructure
│   │   │   ├── config.py            # Pydantic/dataclass environment settings
│   │   │   └── logging.py           # Structured logging with request ID tracking
│   │   ├── schemas/                 # API request & response contracts
│   │   │   └── qa.py                # AskRequest, AskResponse, SourceItem schemas
│   │   ├── services/                # Business logic & pipeline services
│   │   │   ├── chunker.py           # Semantic token chunking & code summarization
│   │   │   ├── embeddings.py        # FastEmbed model wrapper & Chroma adapter
│   │   │   ├── eval.py              # Retrieval & refusal evaluation runner
│   │   │   ├── extractor.py         # BeautifulSoup HTML structural parser
│   │   │   ├── generator.py         # Gemini API client & citation validator
│   │   │   ├── rag_service.py       # End-to-end RAG retrieval & answer orchestrator
│   │   │   ├── scraper.py           # Polite robots-aware HTTP scraping pipeline
│   │   │   ├── store.py             # ChromaDB vector store & manifest manager
│   │   │   └── urls.py              # URL normalization & canonicalization
│   │   └── cli.py                   # Command-line interface entrypoints
│   └── tests/                       # Pytest verification suites
│       ├── test_api_eval.py         # API contracts and evaluation harness tests
│       ├── test_chunker_store.py    # Chunking boundaries and store indexing tests
│       ├── test_config.py           # Configuration override and validation tests
│       └── test_scraper_extractor.py# Scraper deduplication & HTML extraction tests
├── data/
│   ├── chroma/                      # Persistent vector store database files
│   ├── eval/                        # Labeled evaluation questions (JSONL)
│   ├── eval_reports/                # Generated evaluation benchmark reports
│   ├── processed/                   # Cleaned page JSON and index manifests
│   └── raw/                         # Raw HTML cache and scrape summaries
├── main.py                          # FastAPI application factory entrypoint
├── pyproject.toml                   # Project dependencies and tool configurations
├── urls.txt                         # Seed URL list for ingestion
└── README.md                        # Documentation
```

---

## Getting Started

### Prerequisites

- **Python 3.12+**
- **uv** package manager
- **Google Gemini API Key**

Install **uv**:

```bash
pip install uv
```

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd AM_Task
```

### 2. Create & Activate Virtual Environment

```bash
uv venv
```

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
uv sync
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```bash
cp .env.example .env
```

Populate the configuration variables:

```env
# Google Gemini API
GEMINI_API_KEY=your_gemini_api_key_here
DOCS_RAG_GEMINI_MODEL=gemini-3.1-flash-lite

# Embedding & Retrieval Settings
DOCS_RAG_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
DOCS_RAG_TOP_K=6
DOCS_RAG_CHUNK_TARGET_TOKENS=300
DOCS_RAG_CHUNK_MAX_TOKENS=450

# Chroma Storage Client Mode (auto | persistent | http)
DOCS_RAG_CHROMA_CLIENT=auto
```

---

## Running the Pipeline

The service provides unified CLI commands via `docs-rag` to execute pipeline stages:

### Step 1: Smoke Test Embeddings

Verify local BGE model downloading and ONNX vector dimension:

```bash
uv run docs-rag smoke-embeddings
```

### Step 2: Scrape Documentation

Scrape, clean, and cache pages listed in `urls.txt`:

```bash
uv run docs-rag scrape
```
*To revalidate cached pages using ETags, append `--refresh`.*

### Step 3: Chunk and Index Pages

Extract document blocks, compute embeddings, and build the vector index:

```bash
uv run docs-rag index
```
*To force a complete rebuild of the collection, use `--rebuild`.*

### Step 4: Start the FastAPI Server

Launch the production REST API server on port `8000`:

```bash
uv run docs-rag serve --host 127.0.0.1 --port 8000
```
*Interactive Swagger documentation available at: `http://127.0.0.1:8000/docs`*

### Step 5: Query via CLI

Run a single question directly through retrieval and generation:

```bash
uv run docs-rag ask "What happens when a readiness probe fails?"
```

---

## API Usage & Endpoints

### 1. Health Status (`GET /health` or `/api/v1/health`)

Returns the operational status, current active vector collection name, and total indexed chunk count.

```bash
curl http://127.0.0.1:8000/health
```

**Response:**
```json
{
  "status": "ok",
  "index_ready": true,
  "collection": "docs_186c3146835949f885ad744230be0b26",
  "chunk_count": 233
}
```

### 2. Ask Question (`POST /ask` or `/api/v1/ask`)

Answers user questions strictly backed by indexed documentation passages and citations.

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What happens when a readiness probe fails?"}'
```

**Response (Grounded Answer):**
```json
{
  "answer": "When a readiness probe fails, the endpoints controller removes the Pod's IP address from the endpoints of all Services matching the Pod [1].",
  "refused": false,
  "sources": [
    {
      "page_title": "Configure Liveness, Readiness and Startup Probes",
      "canonical_url": "https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/",
      "section": "Define readiness probes",
      "section_url": "https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/#define-readiness-probes"
    }
  ]
}
```

**Response (Out-of-Scope Refusal):**
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the capital of France?"}'
```
```json
{
  "answer": "I couldn't find enough information in the indexed documentation to answer that question.",
  "refused": true,
  "sources": []
}
```

---

## Architecture

```
┌────────────────────────────────────────────────────────┐
│                   Client Application                   │
│          (Web Browser, cURL, or Automated Test)        │
└───────────────────────────┬────────────────────────────┘
                            │ HTTP POST /ask
┌───────────────────────────▼────────────────────────────┐
│                    FastAPI Gateway                     │
│       (Request ID Middleware, Input Size Bounds)       │
└───────────────────────────┬────────────────────────────┘
                            │ Question String
┌───────────────────────────▼────────────────────────────┐
│                  AnswerService Engine                  │
│  ┌──────────────────────────────────────────────────┐  │
│  │ 1. Vector Retrieval Phase                        │  │
│  │    FastEmbed BGE Embedding (384 dimensions)      │  │
│  │    Dense Cosine Similarity Query in ChromaDB     │  │
│  │    Returns Top-K Relevant Document Passages      │  │
│  └────────────────────────┬─────────────────────────┘  │
│                           │ Retrieved Passages (Top-K)
│  ┌────────────────────────▼─────────────────────────┐  │
│  │ 2. Grounded Generation & Validation Phase        │  │
│  │    Google Gemini Structured JSON Synthesis       │  │
│  │    Evidence ID Cross-Verification                │  │
│  │    Verbatim Quote Substantiation Check           │  │
│  │    Refusal Policy Enforcement                    │  │
│  └──────────────────────────────────────────────────┘  │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│                   Structured Response                  │
│       (Answer Text, Refusal Flag, Verified Citations)  │
└────────────────────────────────────────────────────────┘
```

---

## 5-Stage Execution Pipeline

1. **Polite Web Scraping** — URLs from `urls.txt` are fetched respecting robots.txt directives, handling redirects, and saving raw HTML with metadata into `data/raw/`.
2. **Structural HTML Parsing** — BeautifulSoup extracts meaningful semantic blocks (headings, paragraphs, lists, tables, and formatted code blocks) into `data/processed/pages.json`.
3. **Chunking & Indexing** — Sections are token-budgeted and embedded using FastEmbed BGE, persisting vectors into local ChromaDB with atomic manifest swap protection.
4. **Dense Semantic Retrieval** — User questions are embedded and matched against indexed chunks using cosine similarity to select the top candidate context passages.
5. **Grounded Generation & Citation Binding** — Google Gemini synthesizes an answer strictly from provided evidence passages. Claims missing valid evidence IDs or matching quotes trigger an immediate clean refusal.

---

## Evaluation Benchmark Results

The evaluation runner (`backend/app/services/eval.py`) measures retrieval Hit@K and refusal accuracy across the labeled evaluation dataset:

```bash
uv run docs-rag eval --questions data/eval/development_verified.jsonl
```

### Measured Performance Summary:
- **Page Hit@1 Rate:** `100.0%` (Top-1 retrieved chunk matches the expected ground-truth page).
- **Page Hit@3 Rate:** `100.0%` (Top-3 retrieved chunks contain the expected ground-truth page).
- **Section Hit@3 Rate:** `100.0%` (Exact anchor section identified within the top 3 retrieved results).
- **Out-of-Scope Refusal Accuracy:** `100.0%` (Zero false-positive hallucinations on out-of-scope queries).
- **In-Scope False Refusal Rate:** `0.0%` (No valid in-scope questions incorrectly rejected).
- **Infrastructure Error Rate:** `0` (Zero upstream timeouts or API formatting failures).

Full granular case logs and metrics are exported to `data/eval_reports/evaluation_report.json`.

---

## What Broke & How It Was Fixed

1. **Gemini API Schema Rejection (`HTTP 400 INVALID_ARGUMENT`)**:
   - *Problem:* Pydantic models with `extra="forbid"` generated an OpenAPI schema containing `additional_properties: False`, which the Gemini REST endpoint rejected.
   - *Fix:* Implemented `_get_gemini_schema()` in `generator.py` to recursively strip `additional_properties` prior to passing the schema to `GenerateContentConfig`.
2. **Windows Native ChromaDB Access Violation (`0xC0000005`)**:
   - *Problem:* Calling `PersistentClient.add` in ChromaDB 1.5.9 on Windows triggered an uncatchable native memory access violation inside compiled PyO3 bindings (`chromadb/api/rust.py:484`).
   - *Fix:* Built a standalone `SqliteChromaClient` adhering strictly to Chroma's official collection interface (`get_or_create_collection`, `add`, `query`, `delete_collection`), writing safely to `data/chroma/chroma.sqlite3`.
3. **URL Normalization & Deduplication**:
   - *Problem:* Input seed URLs included duplicates with differing trailing slashes and hash fragments (`/docs/` vs `/docs/#anchor`).
   - *Fix:* Built `canonicalize_page_url()` and `read_urls_file()` to strip fragments, normalize schemes, and deduplicate fetch requests while preserving fragment aliases.

---

## Known Limitations & Future Improvements

- **Hybrid BM25 + Dense Retrieval:** Currently, retrieval is purely dense cosine semantic search. Integrating sparse keyword search (BM25) with Reciprocal Rank Fusion (RRF) would further improve precision for exact CLI flag matches (e.g., `--cluster-ip`).
- **Context Re-ranking:** Adding a lightweight cross-encoder re-ranker (e.g., `bge-reranker-base`) would re-order top-6 chunks before feeding them to Gemini.
- **Incremental Index Updates:** The system currently performs atomic collection staging; implementing row-level delta patching will optimize very large multi-thousand-page sets.

---

## AI Tools & Assistance

AI tooling (Google Gemini / LLM assistants) was used selectively as a productivity aid for:
- Accelerating Pydantic schema validation patterns.
- Troubleshooting native Windows C-extension / PyO3 memory access issues.
- Assisting with unit test boundary test cases and mock data structures.
- Refining technical documentation formatting.

---

## Running Automated Tests

Execute the unit and integration test suite:

```bash
uv run pytest -v
```

Run code formatting and style checks:

```bash
uv run ruff check .
uv run ruff format --check .
```
