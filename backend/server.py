"""
FastAPI backend — 100% Local RAG (Ollama)
No API keys required.
"""

import os
import sys
import json
import uuid
import subprocess
import platform
from pathlib import Path
from datetime import datetime

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent))
from rag_engine import RAGEngine, UPLOAD_DIR, HISTORY_DIR

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="Intellidoc Local RAG API", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/files", StaticFiles(directory=str(UPLOAD_DIR)), name="files")

print("[Server] Initializing RAG engine (local / Ollama)…")
engine = RAGEngine()
print("[Server] Ready ✅")


# ── Models ────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    query:      str
    session_id: str

class NewSessionRequest(BaseModel):
    name: str = ""


# ── Health & model info ───────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "ts": datetime.now().isoformat()}

@app.get("/model-info")
def model_info():
    return engine.model_info()


# ── Upload ────────────────────────────────────────────────────────────────────
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    allowed = {".pdf", ".docx", ".doc", ".txt", ".png", ".jpg", ".jpeg", ".webp"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported type: {ext}. Allowed: {sorted(allowed)}")

    dest = UPLOAD_DIR / file.filename
    dest.write_bytes(await file.read())
    result = engine.ingest_document(str(dest))
    return result


# ── Chat ──────────────────────────────────────────────────────────────────────
@app.post("/chat")
def chat(req: ChatRequest):
    if not req.query.strip():
        raise HTTPException(400, "Query cannot be empty")
    try:
        return engine.chat(req.query, req.session_id)
    except Exception as e:
        raise HTTPException(500, str(e))


# ── Sessions ──────────────────────────────────────────────────────────────────
@app.get("/sessions")
def list_sessions():
    return engine.list_sessions()

@app.post("/sessions/new")
def new_session(req: NewSessionRequest):
    sid = str(uuid.uuid4())[:8]
    return {"session_id": sid, "name": req.name or f"Chat {sid}"}

@app.get("/sessions/{session_id}/history")
def get_history(session_id: str):
    return {"session_id": session_id, "history": engine.load_history(session_id)}

@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    p = HISTORY_DIR / f"{session_id}.json"
    if p.exists():
        p.unlink()
    engine._chat_sessions.pop(session_id, None)
    return {"deleted": session_id}


# ── Documents ─────────────────────────────────────────────────────────────────
@app.get("/documents")
def list_documents():
    return engine.list_documents()

@app.get("/documents/{filename}/summary")
def document_summary(filename: str):
    return {"filename": filename, "summary": engine.get_document_summary(filename)}

@app.get("/documents/{filename}/download")
def download_document(filename: str):
    path = UPLOAD_DIR / filename
    if not path.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(str(path), filename=filename)

@app.post("/documents/{filename}/open")
def open_document(filename: str):
    path = UPLOAD_DIR / filename
    if not path.exists():
        raise HTTPException(404, "File not found")
    try:
        sys_name = platform.system()
        if sys_name == "Darwin":
            subprocess.Popen(["open", str(path)])
        elif sys_name == "Windows":
            os.startfile(str(path))
        else:
            subprocess.Popen(["xdg-open", str(path)])
        return {"opened": filename, "path": str(path.resolve())}
    except Exception as e:
        return {"opened": filename, "path": str(path.resolve()), "note": str(e)}

@app.delete("/documents/{filename}")
def delete_document(filename: str):
    path = UPLOAD_DIR / filename
    if path.exists():
        path.unlink()
    return {"deleted": filename}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
