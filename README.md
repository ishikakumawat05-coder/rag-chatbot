# 🔷 Intellidoc — Local Marketing RAG (Zero API Cost)

100% local RAG system. No API keys, no internet required after setup. Powered by **Ollama** for both chat and vision, with local vector embeddings.

---

## ✨ What it does

| Feature | How |
|---|---|
| 📄 PDF text + tables | PyMuPDF extracts every page |
| 🖼️ Image/chart analysis | LLaVA (local vision model) describes every image |
| 📊 Table Q&A | Tables parsed and stored as searchable chunks |
| 🧠 Semantic search | ChromaDB + sentence-transformers (local, 90MB) |
| 💬 Chat memory | Persistent JSON sessions, loads instantly |
| 📂 Open source files | One-click opens your PDF viewer / Word |
| ⚡ Fast | Embeddings cached; no API round-trips for search |
| 🔒 Private | Nothing leaves your machine |

---

## 🖥️ Requirements

- **Python 3.9+**
- **Ollama** — [ollama.com](https://ollama.com) (free, runs locally)
- ~8 GB disk space for models
- 8 GB RAM minimum (16 GB recommended for llama3.2)

---

## 🚀 Quick Start

### Step 1 — Install Ollama

**macOS / Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows:** Download the installer from [ollama.com](https://ollama.com)

### Step 2 — Run the startup script

**macOS / Linux:**
```bash
cd rag_system
chmod +x start.sh
./start.sh
```

**Windows:** Double-click `start.bat`

The script automatically:
1. Starts the Ollama server
2. Downloads `llama3.2` (chat) and `llava` (vision) if not present
3. Installs Python dependencies
4. Starts the FastAPI backend
5. Opens the UI in your browser

---

## 🤖 Models Used

| Role | Default model | RAM needed |
|---|---|---|
| Chat / Q&A | `llama3.2` (3B) | ~4 GB |
| Vision / images | `llava` (7B) | ~5 GB |
| Embeddings | `all-MiniLM-L6-v2` (local, fast) | ~200 MB |

### Swap models easily

```bash
# Use a bigger, smarter chat model
OLLAMA_CHAT_MODEL=llama3.1:8b ./start.sh

# Use Mistral instead
OLLAMA_CHAT_MODEL=mistral ./start.sh

# Use Qwen 2.5 (excellent for structured data)
OLLAMA_CHAT_MODEL=qwen2.5 ./start.sh

# Use a better vision model
OLLAMA_VISION_MODEL=llava:13b ./start.sh
```

Or set them in a `.env` file:
```
OLLAMA_CHAT_MODEL=llama3.1:8b
OLLAMA_VISION_MODEL=llava:13b
```

---

## 📂 Project Structure

```
rag_system/
├── backend/
│   ├── server.py        ← FastAPI REST API
│   └── rag_engine.py    ← Core RAG logic (Ollama client, parsing, vector search)
├── frontend/
│   └── index.html       ← Chat UI (single file, no build step)
├── uploads/             ← Drop your documents here
├── chroma_db/           ← Vector embeddings (auto-created, persistent)
├── chat_history/        ← Conversation logs per session (JSON)
├── requirements.txt
├── start.sh             ← macOS / Linux launcher
├── start.bat            ← Windows launcher
└── README.md
```

---

## 🔌 API Reference

Base URL: `http://localhost:8000`

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/model-info` | Ollama status + model names |
| POST | `/upload` | Upload a document (multipart) |
| POST | `/chat` | Send a message `{query, session_id}` |
| GET | `/sessions` | List all chat sessions |
| POST | `/sessions/new` | Create new session |
| GET | `/sessions/{id}/history` | Full conversation history |
| DELETE | `/sessions/{id}` | Delete session |
| GET | `/documents` | List uploaded docs |
| GET | `/documents/{name}/summary` | AI summary of document |
| POST | `/documents/{name}/open` | Open with OS default app |
| GET | `/documents/{name}/download` | Download file |

Interactive docs: `http://localhost:8000/docs`

---

## 🧠 Architecture

```
Document → Parse (PyMuPDF/docx) → Chunk (600 chars, 80 overlap)
         → Images → LLaVA describe → store as text chunk
         → Embed (sentence-transformers, local) → ChromaDB

User Query → Embed → Vector search (cosine) → Top-8 chunks
           → Prompt: system + last 10 turns + context + query
           → Ollama (llama3.2) → Answer
           → Save to session JSON
```

---

## 🛠️ Troubleshooting

**Ollama not starting:**
```bash
ollama serve          # start manually
ollama list           # check what models are downloaded
ollama pull llama3.2  # re-download chat model
ollama pull llava     # re-download vision model
```

**Port 8000 busy:**
```bash
lsof -ti:8000 | xargs kill -9
```

**Reset vector DB (if embeddings corrupt):**
```bash
rm -rf chroma_db/
# restart — documents will re-index on next upload
```

**Slow responses:**
- Use a smaller model: `OLLAMA_CHAT_MODEL=llama3.2:1b ./start.sh`
- Reduce chunk retrieval in `rag_engine.py`: change `k=8` to `k=4`

---

## 💡 Recommended Free Models

```bash
ollama pull llama3.2          # best small model (default)
ollama pull llama3.1:8b       # smarter, needs 8GB RAM
ollama pull mistral           # fast and capable
ollama pull qwen2.5           # excellent for documents/tables
ollama pull llava             # vision (default)
ollama pull llava:13b         # better vision, needs 16GB RAM
```

No API keys. No cost. No data leaves your machine. 🔒
