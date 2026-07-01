#!/usr/bin/env bash
# ─── Intellidoc Local RAG — Startup Script ────────────────────────────────────
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║     Intellidoc — Local RAG (Ollama / No Key)    ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

# ── Python check ──────────────────────────────────────────────────────────────
if ! command -v python3 &>/dev/null; then
  echo "❌ Python 3 is required. Install: https://python.org"
  exit 1
fi
echo "✅ Python: $(python3 --version)"

# ── Ollama check ──────────────────────────────────────────────────────────────
echo ""
if ! command -v ollama &>/dev/null; then
  echo "⚠️  Ollama not found."
  echo "   Install from: https://ollama.com"
  echo "   Then re-run this script."
  echo ""
  echo "   Quick install (Linux):"
  echo "   curl -fsSL https://ollama.com/install.sh | sh"
  echo ""
  read -p "Continue anyway? (y/N): " ans
  [[ "$ans" =~ ^[Yy]$ ]] || exit 1
else
  echo "✅ Ollama found: $(ollama --version 2>/dev/null | head -1)"
fi

# ── Ollama server ─────────────────────────────────────────────────────────────
if ! curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
  echo ""
  echo "🚀 Starting Ollama server…"
  ollama serve &>/tmp/ollama.log &
  sleep 3
  if curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "✅ Ollama server started"
  else
    echo "⚠️  Could not start Ollama automatically."
    echo "   Run manually in another terminal: ollama serve"
  fi
else
  echo "✅ Ollama server already running"
fi

# ── Pull models if missing ────────────────────────────────────────────────────
echo ""
CHAT_MODEL="${OLLAMA_CHAT_MODEL:-llama3.2}"
VISION_MODEL="${OLLAMA_VISION_MODEL:-llava}"

pull_if_missing() {
  local model="$1"
  local label="$2"
  if ollama list 2>/dev/null | grep -q "^${model%%:*}"; then
    echo "✅ $label ($model) already downloaded"
  else
    echo "📥 Downloading $label ($model) — this may take a few minutes…"
    ollama pull "$model"
    echo "✅ $label ready"
  fi
}

pull_if_missing "$CHAT_MODEL"   "Chat model"
pull_if_missing "$VISION_MODEL" "Vision model"

# ── Python virtual env ────────────────────────────────────────────────────────
echo ""
if [ ! -d "venv" ]; then
  echo "📦 Creating virtual environment…"
  python3 -m venv venv
fi
source venv/bin/activate

echo "📦 Installing Python dependencies…"
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo "✅ Dependencies ready"

# ── Create dirs ───────────────────────────────────────────────────────────────
mkdir -p uploads chroma_db chat_history

# ── Start backend ─────────────────────────────────────────────────────────────
echo ""
echo "🚀 Starting backend on http://localhost:8000 …"
cd backend
OLLAMA_CHAT_MODEL="$CHAT_MODEL" OLLAMA_VISION_MODEL="$VISION_MODEL" python server.py &
BACKEND_PID=$!
cd ..

echo "⏳ Waiting for backend…"
for i in {1..20}; do
  if curl -sf http://localhost:8000/health >/dev/null 2>&1; then
    echo "✅ Backend ready"; break
  fi
  sleep 1
done

# ── Open frontend ─────────────────────────────────────────────────────────────
echo ""
FRONTEND="$SCRIPT_DIR/frontend/index.html"
if   [[ "$OSTYPE" == "darwin"* ]]; then open "$FRONTEND"
elif [[ "$OSTYPE" == "linux-gnu"* ]]; then xdg-open "$FRONTEND" 2>/dev/null || true
elif [[ "$OSTYPE" == "msys"* || "$OSTYPE" == "win32"* ]]; then start "$FRONTEND"
fi

echo ""
echo "═══════════════════════════════════════════════════"
echo "  ✅ Intellidoc is running — 100% local!"
echo ""
echo "  🤖 Chat model:   $CHAT_MODEL"
echo "  🖼️  Vision model: $VISION_MODEL"
echo "  🔌 Ollama:       http://localhost:11434"
echo "  🔌 Backend API:  http://localhost:8000"
echo "  🌐 Frontend:     $FRONTEND"
echo "  📂 Uploads:      $SCRIPT_DIR/uploads/"
echo ""
echo "  To change models:"
echo "    OLLAMA_CHAT_MODEL=mistral ./start.sh"
echo "    OLLAMA_CHAT_MODEL=qwen2.5 ./start.sh"
echo "═══════════════════════════════════════════════════"
echo ""
echo "Press Ctrl+C to stop."

trap "kill $BACKEND_PID 2>/dev/null; echo ''; echo 'Stopped.'; exit 0" INT TERM
wait $BACKEND_PID
