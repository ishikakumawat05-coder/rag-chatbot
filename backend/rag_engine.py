"""
Industry-Ready RAG Engine — 100% Local (Ollama)
Handles: PDF/DOCX/images, chunking, embeddings, vector search, chat memory, table extraction
No API keys required. Everything runs on your machine.
"""

import os
import json
import time
import hashlib
import base64
import re
import requests
from pathlib import Path
from datetime import datetime

# ── optional heavy deps ───────────────────────────────────────────────────────
try:
    import fitz          # PyMuPDF
    HAS_PYMUPDF = True
except ImportError:
    HAS_PYMUPDF = False

try:
    import chromadb
    from chromadb.config import Settings
    HAS_CHROMA = True
except ImportError:
    HAS_CHROMA = False

try:
    from sentence_transformers import SentenceTransformer
    HAS_ST = True
except ImportError:
    HAS_ST = False

try:
    import docx
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

try:
    from PIL import Image
    import io
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# ─────────────────────────────────────────────────────────────────────────────

UPLOAD_DIR  = Path("uploads")
HISTORY_DIR = Path("chat_history")
CHROMA_DIR  = Path("chroma_db")

for d in [UPLOAD_DIR, HISTORY_DIR, CHROMA_DIR]:
    d.mkdir(exist_ok=True)

# ── Ollama settings ───────────────────────────────────────────────────────────
OLLAMA_BASE   = os.getenv("OLLAMA_BASE_URL",     "http://localhost:11434")
CHAT_MODEL    = os.getenv("OLLAMA_CHAT_MODEL",   "llama3.2:1b")        # text Q&A
VISION_MODEL  = os.getenv("OLLAMA_VISION_MODEL", "llava")           # image description
EMBED_MODEL   = os.getenv("OLLAMA_EMBED_MODEL",  "nomic-embed-text")# embeddings (optional)


class OllamaClient:
    """Thin wrapper around the Ollama REST API."""

    def __init__(self, base_url: str = OLLAMA_BASE):
        self.base = base_url.rstrip("/")

    # ── availability ──────────────────────────────────────────────────────────
    def is_running(self) -> bool:
        try:
            r = requests.get(f"{self.base}/api/tags", timeout=3)
            return r.status_code == 200
        except Exception:
            return False

    def list_models(self) -> list[str]:
        try:
            r = requests.get(f"{self.base}/api/tags", timeout=5)
            return [m["name"] for m in r.json().get("models", [])]
        except Exception:
            return []

    def pull_model(self, model: str):
        """Pull a model if not already present (blocking, shows progress)."""
        print(f"[Ollama] Pulling model: {model} …")
        with requests.post(
            f"{self.base}/api/pull",
            json={"name": model},
            stream=True,
            timeout=600,
        ) as r:
            for line in r.iter_lines():
                if line:
                    d      = json.loads(line)
                    status = d.get("status", "")
                    if "pulling" in status or "verifying" in status:
                        pct = ""
                        if d.get("total"):
                            pct = f" {100 * d.get('completed', 0) // d['total']}%"
                        print(f"\r  {status}{pct}   ", end="", flush=True)
            print()

    def ensure_model(self, model: str):
        names = [m.split(":")[0] for m in self.list_models()]
        if model.split(":")[0] not in names:
            self.pull_model(model)

    # ── text generation ───────────────────────────────────────────────────────
    def chat(
        self,
        messages: list[dict],
        model: str = None,
        system: str = "",
        temperature: float = 0.2,
    ) -> str:
        model   = model or CHAT_MODEL
        payload = {
            "model":    model,
            "messages": messages,
            "stream":   False,
            "options":  {"temperature": temperature, "num_ctx": 2048, "num_predict": 512},
        }
        if system:
            payload["system"] = system

        r = requests.post(f"{self.base}/api/chat", json=payload, timeout=500)
        r.raise_for_status()
        return r.json()["message"]["content"]

    # ── vision ────────────────────────────────────────────────────────────────
    def describe_image(self, b64: str, prompt: str, model: str = None) -> str:
        model = model or VISION_MODEL
        r = requests.post(
            f"{self.base}/api/generate",
            json={
                "model":   model,
                "prompt":  prompt,
                "images":  [b64],
                "stream":  False,
                "options": {"temperature": 0.1, "num_ctx": 2048},
            },
            timeout=300,
        )
        r.raise_for_status()
        return r.json()["response"]

    # ── embeddings ────────────────────────────────────────────────────────────
    def embed(self, text: str, model: str = None) -> list[float]:
        model = model or EMBED_MODEL
        r = requests.post(
            f"{self.base}/api/embeddings",
            json={"model": model, "prompt": text},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()["embedding"]

    def embed_batch(self, texts: list[str], model: str = None) -> list[list[float]]:
        return [self.embed(t, model) for t in texts]


class RAGEngine:
    """Full-featured local RAG engine powered by Ollama."""

    def __init__(self):
        self.ollama = OllamaClient()

        if not self.ollama.is_running():
            print(
                "\n⚠️  Ollama is NOT running!\n"
                "   1. Install Ollama: https://ollama.com\n"
                "   2. Run in a terminal: ollama serve\n"
                "   3. Restart this app\n"
            )
        else:
            print("[RAG] Ollama connected ✅")
            self._ensure_models()

        # Prefer sentence-transformers for speed; fall back to Ollama embeddings
        if HAS_ST:
            print("[RAG] Loading local embedder (sentence-transformers)…")
            self._st       = SentenceTransformer("all-MiniLM-L6-v2")
            self._use_st   = True
        else:
            self._st     = None
            self._use_st = False
            print("[RAG] Using Ollama for embeddings")

        # Vector DB
        if HAS_CHROMA:
            self.chroma = chromadb.PersistentClient(
                path=str(CHROMA_DIR),
                settings=Settings(anonymized_telemetry=False),
            )
            self.collection = self.chroma.get_or_create_collection(
                "company_docs",
                metadata={"hnsw:space": "cosine"},
            )
        else:
            self.chroma     = None
            self.collection = None
            print("[RAG] chromadb not found — keyword fallback active")

        self._doc_store: list[dict]          = []
        self._chat_sessions: dict[str, list] = {}
        self._ingested: set[str]             = set()
        self._load_ingestion_index()

    def _ensure_models(self):
        for model in [CHAT_MODEL, VISION_MODEL]:
            try:
                self.ollama.ensure_model(model)
            except Exception as e:
                print(f"[RAG] Could not ensure model {model}: {e}")

    # ── embed dispatcher ──────────────────────────────────────────────────────
    def _embed(self, text: str) -> list[float]:
        if self._use_st:
            return self._st.encode([text])[0].tolist()
        return self.ollama.embed(text)

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        if self._use_st:
            return self._st.encode(texts, batch_size=32).tolist()
        return self.ollama.embed_batch(texts)

    # ── ingestion index ───────────────────────────────────────────────────────
    def _index_path(self):
        return CHROMA_DIR / "ingested_index.json"

    def _load_ingestion_index(self):
        p = self._index_path()
        if p.exists():
            with open(p) as f:
                self._ingested = set(json.load(f))

    def _save_ingestion_index(self):
        with open(self._index_path(), "w") as f:
            json.dump(list(self._ingested), f)

    def _file_hash(self, path: Path) -> str:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    # ── document ingestion ────────────────────────────────────────────────────
    def ingest_document(self, file_path: str) -> dict:
        path  = Path(file_path)
        fhash = self._file_hash(path)

        if fhash in self._ingested:
            return {"status": "skipped", "message": "Already ingested", "file": path.name}

        ext   = path.suffix.lower()
        start = time.time()

        if ext == ".pdf":
            chunks, images = self._parse_pdf(path)
        elif ext in (".docx", ".doc"):
            chunks, images = self._parse_docx(path)
        elif ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            chunks, images = self._parse_image_file(path)
        elif ext == ".txt":
            chunks = self._parse_txt(path)
            images = []
        else:
            return {"status": "error", "message": f"Unsupported: {ext}"}

        if not chunks:
            return {"status": "error", "message": "No text extracted"}

        self._embed_and_store(chunks, path.name)
        for c in chunks:
            c["file"] = path.name
            self._doc_store.append(c)

        self._ingested.add(fhash)
        self._save_ingestion_index()

        return {
            "status":  "success",
            "file":    path.name,
            "chunks":  len(chunks),
            "images":  len(images),
            "elapsed": round(time.time() - start, 2),
        }

    # ── parsers ───────────────────────────────────────────────────────────────
    def _parse_pdf(self, path: Path):
        if not HAS_PYMUPDF:
            return [], []

        chunks = []
        images = []
        doc    = fitz.open(str(path))

        for page_num, page in enumerate(doc, 1):
            # Plain text
            text = page.get_text("text").strip()
            if text:
                for t in self._split_text(text):
                    chunks.append({"text": t, "page": page_num, "type": "text", "source": path.name})

            # Tables (heuristic: lines with multiple spans)
            table_lines = []
            for block in page.get_text("dict")["blocks"]:
                if block["type"] == 0:
                    for line in block.get("lines", []):
                        spans = [s["text"] for s in line.get("spans", []) if s["text"].strip()]
                        if len(spans) > 1:
                            table_lines.append(" | ".join(spans))
            if table_lines:
                chunks.append({
                    "text":   f"[TABLE page {page_num}]\n" + "\n".join(table_lines),
                    "page":   page_num,
                    "type":   "table",
                    "source": path.name,
                })

            # Images → LLaVA
            for img in page.get_images(full=True):
                try:
                    base_img = doc.extract_image(img[0])
                    b64      = base64.b64encode(base_img["image"]).decode()
                    desc     = self._describe_image(b64, path.name, page_num)
                    chunks.append({
                        "text":   f"[IMAGE page {page_num}] {desc}",
                        "page":   page_num,
                        "type":   "image",
                        "source": path.name,
                    })
                    images.append({"page": page_num})
                except Exception:
                    pass

        doc.close()
        return chunks, images

    def _parse_docx(self, path: Path):
        if not HAS_DOCX:
            return [], []
        doc      = docx.Document(str(path))
        all_text = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for tbl in doc.tables:
            rows = [" | ".join(c.text.strip() for c in row.cells) for row in tbl.rows]
            all_text.append("[TABLE]\n" + "\n".join(rows))
        chunks = [
            {"text": t, "page": 1, "type": "text", "source": path.name}
            for t in self._split_text("\n".join(all_text))
        ]
        return chunks, []

    def _parse_image_file(self, path: Path):
        b64  = base64.b64encode(path.read_bytes()).decode()
        desc = self._describe_image(b64, path.name, 1)
        return [{"text": f"[IMAGE FILE] {desc}", "page": 1, "type": "image", "source": path.name}], [{}]

    def _parse_txt(self, path: Path):
        return [
            {"text": t, "page": 1, "type": "text", "source": path.name}
            for t in self._split_text(path.read_text(errors="ignore"))
        ]

    # ── LLaVA image description ───────────────────────────────────────────────
    def _describe_image(self, b64: str, source: str, page: int) -> str:
        if not self.ollama.is_running():
            return f"Image from {source} page {page} (Ollama offline)"
        try:
            return self.ollama.describe_image(
                b64,
                "Describe ALL content in this image: text, numbers, charts, tables, logos, "
                "diagrams, or any data visible. Be precise and thorough.",
            )
        except Exception as e:
            return f"Image from {source} page {page} (vision error: {e})"

    # ── text splitting ─────────────────────────────────────────────────────────
    def _split_text(self, text: str, chunk_size: int = 600, overlap: int = 80) -> list[str]:
        text   = re.sub(r"\s+", " ", text).strip()
        chunks = []
        start  = 0
        while start < len(text):
            end = start + chunk_size
            if end < len(text):
                for sep in (". ", ".\n", "\n\n", "\n", " "):
                    idx = text.rfind(sep, start, end)
                    if idx > start + chunk_size // 2:
                        end = idx + len(sep)
                        break
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start = end - overlap
        return chunks

    # ── vector store ──────────────────────────────────────────────────────────
    def _embed_and_store(self, chunks: list[dict], filename: str):
        if not self.collection:
            return
        texts      = [c["text"] for c in chunks]
        embeddings = self._embed_batch(texts)
        ids        = [f"{filename}_{i}_{int(time.time())}" for i in range(len(chunks))]
        metadatas  = [
            {"source": c.get("source", filename), "page": str(c.get("page", 1)), "type": c.get("type", "text")}
            for c in chunks
        ]
        for i in range(0, len(chunks), 500):
            self.collection.add(
                ids=ids[i:i+500],
                documents=texts[i:i+500],
                embeddings=embeddings[i:i+500],
                metadatas=metadatas[i:i+500],
            )

    # ── retrieval ─────────────────────────────────────────────────────────────
    def retrieve(self, query: str, k: int = 8) -> list[dict]:
        if self.collection and self.collection.count() > 0:
            q_emb = self._embed(query)
            res   = self.collection.query(
                query_embeddings=[q_emb],
                n_results=min(k, self.collection.count()),
                include=["documents", "metadatas", "distances"],
            )
            return [
                {
                    "text":   doc,
                    "source": meta.get("source", ""),
                    "page":   meta.get("page", "1"),
                    "type":   meta.get("type", "text"),
                    "score":  round(1 - dist, 3),
                }
                for doc, meta, dist in zip(
                    res["documents"][0], res["metadatas"][0], res["distances"][0]
                )
            ]
        # Keyword fallback
        q_low = query.lower()
        return [
            {**c, "score": 0.5}
            for c in self._doc_store
            if q_low in c["text"].lower()
        ][:k]

    # ── session memory ────────────────────────────────────────────────────────
    def load_history(self, sid: str) -> list[dict]:
        if sid in self._chat_sessions:
            return self._chat_sessions[sid]
        p = HISTORY_DIR / f"{sid}.json"
        history = json.loads(p.read_text()) if p.exists() else []
        self._chat_sessions[sid] = history
        return history

    def save_history(self, sid: str, history: list[dict]):
        self._chat_sessions[sid] = history
        with open(HISTORY_DIR / f"{sid}.json", "w") as f:
            json.dump(history, f, indent=2, default=str)

    def list_sessions(self) -> list[dict]:
        sessions = []
        for p in sorted(HISTORY_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            history = json.loads(p.read_text())
            if not history:
                continue
            first = next((m["content"] for m in history if m["role"] == "user"), "")
            sessions.append({
                "id":      p.stem,
                "preview": (first[:60] + "…") if len(first) > 60 else first,
                "count":   len(history),
                "mtime":   p.stat().st_mtime,
            })
        return sessions

    # ── main chat ─────────────────────────────────────────────────────────────
    def chat(self, query: str, session_id: str, k: int = 8) -> dict:
        t0      = time.time()
        history = self.load_history(session_id)
        chunks  = self.retrieve(query, k=k)
        context = self._build_context(chunks)
        intent  = self._detect_intent(query)
        system  = self._system_prompt(intent)

        messages = [{"role": m["role"], "content": m["content"]} for m in history[-10:]]
        messages.append({
            "role":    "user",
            "content": f"<context>\n{context}\n</context>\n\nQuestion: {query}",
        })

        answer = self.ollama.chat(messages, system=system)

        history.append({"role": "user",      "content": query,  "ts": datetime.now().isoformat()})
        history.append({"role": "assistant", "content": answer, "ts": datetime.now().isoformat()})
        self.save_history(session_id, history)

        return {
            "answer":  answer,
            "sources": self._dedupe_sources(chunks),
            "intent":  intent,
            "elapsed": round(time.time() - t0, 2),
            "model":   CHAT_MODEL,
        }

    # ── helpers ───────────────────────────────────────────────────────────────
    def _detect_intent(self, query: str) -> str:
        q = query.lower()
        if any(w in q for w in ["summar", "overview", "brief", "recap", "tldr"]):  return "summary"
        if any(w in q for w in ["table", "row", "column", "spreadsheet"]):         return "table"
        if any(w in q for w in ["image", "picture", "photo", "diagram", "chart"]): return "image"
        if any(w in q for w in ["open", "show file", "view file"]):                return "open_file"
        return "general"

    def _build_context(self, chunks: list[dict]) -> str:
        if not chunks:
            return "No relevant documents found."
        return "\n\n".join(
            f"[{i}] Source: {c['source']} | Page: {c['page']} | Type: {c['type']}\n{c['text']}"
            for i, c in enumerate(chunks, 1)
        )

    def _dedupe_sources(self, chunks: list[dict]) -> list[dict]:
        seen = {}
        for c in chunks:
            k = c["source"]
            if k not in seen:
                seen[k] = {"file": c["source"], "pages": set(), "score": c["score"]}
            seen[k]["pages"].add(c["page"])
        return [{"file": v["file"], "pages": sorted(v["pages"]), "score": v["score"]} for v in seen.values()]

    def _system_prompt(self, intent: str) -> str:
        base = (
            "You are an expert AI assistant for a marketing team with access to company documents. "
            "Always cite your sources (document name + page). Be precise, professional, and thorough. "
            "If the answer is not in the provided context, clearly say so. "
            "Use markdown for clear formatting.\n\n"
        )
        extras = {
            "summary":   "Provide a structured executive summary: Key Points, Main Findings, Actionable Insights.",
            "table":     "Extract and present all table data cleanly. Use markdown tables where possible.",
            "image":     "Describe all visual elements thoroughly: text, numbers, charts, diagrams.",
            "open_file": "Provide the exact filename and confirm which document to open.",
            "general":   "Answer comprehensively using all relevant information from the documents.",
        }
        return base + extras.get(intent, extras["general"])

    def list_documents(self) -> list[dict]:
        docs = []
        for p in UPLOAD_DIR.iterdir():
            if p.is_file() and not p.name.startswith("."):
                docs.append({"name": p.name, "size": p.stat().st_size,
                              "ext": p.suffix.lower(), "path": str(p.resolve()),
                              "mtime": p.stat().st_mtime})
        return sorted(docs, key=lambda x: x["mtime"], reverse=True)

    def get_document_summary(self, filename: str) -> str:
        chunks  = [c for c in self._doc_store if c.get("source") == filename] or self.retrieve(filename, k=10)
        if not chunks:
            return "No content found for this document."
        return self.ollama.chat(
            [{"role": "user", "content": f"Summarize this document:\n\n{self._build_context(chunks[:8])}"}],
            system="You are a document analyst. Give a concise executive summary with main topics and key data.",
        )

    def model_info(self) -> dict:
        running = self.ollama.is_running()
        return {
            "ollama_running":   running,
            "ollama_url":       OLLAMA_BASE,
            "chat_model":       CHAT_MODEL,
            "vision_model":     VISION_MODEL,
            "embed_model":      EMBED_MODEL,
            "available_models": self.ollama.list_models() if running else [],
            "embedder":         "sentence-transformers (local)" if self._use_st else f"ollama/{EMBED_MODEL}",
        }
