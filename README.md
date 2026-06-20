# 📚 RAG Document Q&A

A self-hosted **Retrieval-Augmented Generation (RAG)** application that lets you upload PDF documents and ask questions about their content. Powered by **vector embeddings** (sqlite-vss) and any **OpenAI-compatible LLM API**.

## Features

- **PDF Upload & Parsing** — drag & drop PDF files, automatic text extraction and chunking
- **Vector Search** — semantic similarity search using sqlite-vss (FAISS-backed) with 384-dim embeddings
- **Local Embeddings** — `all-MiniLM-L6-v2` ONNX model runs on CPU, no GPU or external API needed
- **Chat Interface** — ask questions in natural language, get AI answers grounded in your documents
- **Chat History** — conversation history persisted per document
- **Multi-language** — works with English, Indonesian, and other languages
- **Source Citations** — every answer shows which document chunks were used (with similarity scores)
- **Any LLM** — plug in OpenAI, Anthropic, local Ollama, or any OpenAI-compatible API

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Browser (Frontend)                    │
│              Vanilla JS + Fetch API                      │
└──────────────────────┬──────────────────────────────────┘
                       │ HTTP (REST)
┌──────────────────────▼──────────────────────────────────┐
│               Express.js (Node.js Server)                │
│  index.js — routes: /api/upload, /api/ask, /api/docs     │
├─────────────────────────────────────────────────────────┤
│  src/pdf.js         │ PDF parsing + text chunking        │
│  src/embeddings.js  │ ONNX local embeddings (384-dim)    │
│  src/rag.js         │ RAG pipeline: search + LLM call    │
│  src/db.js          │ SQLite + sqlite-vss vector store   │
└──────────────────────┬──────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────┐
│  SQLite + sqlite-vss (FAISS)  │  OpenAI-compatible LLM  │
│  - documents table            │  (OpenAI / Ollama / ...) │
│  - chunks table               │                          │
│  - vss_chunks virtual table   │                          │
│  - chat_history table         │                          │
└─────────────────────────────────────────────────────────┘
```

## How It Works

1. **Upload** — PDF is parsed, text extracted, split into ~1000-char overlapping chunks
2. **Embed** — Each chunk is embedded into a 384-dim vector using `all-MiniLM-L6-v2` (local ONNX)
3. **Store** — Vectors stored in sqlite-vss (FAISS index inside SQLite)
4. **Query** — User question is embedded, then top-5 similar chunks are retrieved via vector search
5. **Answer** — Retrieved chunks + question sent to LLM with a system prompt; LLM generates grounded answer

## Quick Start

### Prerequisites

- **Node.js** 18+ (tested on 22)
- **npm** or **pnpm**

### Install

```bash
git clone https://github.com/syawqy/rag-doc-qa.git
cd rag-doc-qa
npm install
```

### Configure

Create a `.env` file:

```env
PORT=3020

# LLM API (any OpenAI-compatible endpoint)
LLM_API_URL=https://api.openai.com/v1/chat/completions
LLM_API_KEY=sk-your-api-key
LLM_MODEL=gpt-4o-mini

# Optional
LLM_MAX_TOKENS=1024
LLM_TEMPERATURE=0.3
```

**Supported LLM backends** (anything with an OpenAI-compatible `/v1/chat/completions` endpoint):

| Provider | LLM_API_URL | Notes |
|----------|-------------|-------|
| OpenAI | `https://api.openai.com/v1/chat/completions` | GPT-4o, GPT-4o-mini, etc. |
| Ollama | `http://localhost:11434/v1/chat/completions` | Local, free, set `LLM_API_KEY=ollama` |
| vLLM | `http://localhost:8000/v1/chat/completions` | Self-hosted models |
| OpenRouter | `https://openrouter.ai/api/v1/chat/completions` | Multi-provider proxy |
| Anthropic (via proxy) | Use LiteLLM or similar | Claude models |

### Run

```bash
# Production
npm start

# Development (auto-restart on changes)
npm run dev
```

Open `http://localhost:3020` in your browser.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/upload` | Upload PDF (multipart/form-data, field: `pdf`) |
| `GET` | `/api/documents` | List all uploaded documents |
| `DELETE` | `/api/documents/:id` | Delete a document and its chunks |
| `POST` | `/api/ask` | Ask a question (`{ question, docId }`) |
| `GET` | `/api/chat/:docId` | Get chat history for a document |
| `DELETE` | `/api/chat/:docId` | Clear chat history |
| `GET` | `/api/stats` | App stats (document count, vector count, etc.) |
| `GET` | `/api/health` | Health check |

### Example: Upload a PDF

```bash
curl -X POST http://localhost:3020/api/upload \
  -F "pdf=@./my-document.pdf"
```

### Example: Ask a Question

```bash
curl -X POST http://localhost:3020/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is API versioning?", "docId": "your-doc-id"}'
```

Response:

```json
{
  "answer": "API versioning is the practice of managing changes to an API...",
  "sources": [
    {
      "content": "API versioning allows developers to evolve...",
      "similarity": "58%"
    }
  ]
}
```

## Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Server | Express.js 5 | HTTP API + static file serving |
| Database | SQLite (better-sqlite3) | Documents, chunks, chat history |
| Vector DB | sqlite-vss (FAISS) | Similarity search on embeddings |
| Embeddings | @xenova/transformers | Local ONNX inference (all-MiniLM-L6-v2) |
| PDF Parsing | pdf-parse | Text extraction from PDF |
| Frontend | Vanilla HTML/CSS/JS | Single-page chat interface |

## Performance

| Metric | Value |
|--------|-------|
| Embedding model | all-MiniLM-L6-v2 (384-dim, ~80MB) |
| Embedding speed | ~50ms per chunk (CPU) |
| Search speed | <50ms for top-5 results |
| RAM usage | ~150MB (model loaded + index) |
| Max PDF size | 20MB |

## Why sqlite-vss?

Instead of deploying a separate vector database (Pinecone, Weaviate, Qdrant, Milvus), this app uses **sqlite-vss** — a SQLite extension that brings FAISS-powered vector search directly into your existing SQLite database.

**Benefits:**
- **Zero infrastructure** — no extra containers, ports, or services
- **Single file** — your vectors live in the same `.db` file as your data
- **FAISS backend** — battle-tested similarity search from Meta
- **Easy backup** — just copy the `.db` file

## Project Structure

```
rag-doc-qa/
├── index.js              # Express server, routes, middleware
├── package.json
├── .env                  # Configuration (git-ignored)
├── .gitignore
├── public/
│   └── index.html        # Frontend (single-page app)
├── src/
│   ├── db.js             # SQLite + sqlite-vss setup, queries
│   ├── embeddings.js     # ONNX embedding model (local)
│   ├── pdf.js            # PDF parsing and text chunking
│   └── rag.js            # RAG pipeline (search + LLM)
└── uploads/              # Uploaded PDF files (git-ignored)
```

## License

MIT

## Author

**Syauqi Fuadi** — [GitHub](https://github.com/syawqy)
