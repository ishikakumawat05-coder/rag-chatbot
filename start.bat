@echo off
REM ─── Intellidoc Local RAG — Windows Startup ───────────────────────────────
cd /d "%~dp0"

echo.
echo ╔══════════════════════════════════════════════════╗
echo ║     Intellidoc — Local RAG (Ollama / No Key)    ║
echo ╚══════════════════════════════════════════════════╝
echo.

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (echo ❌ Python 3 required: https://python.org & pause & exit /b 1)
echo ✅ Python found

REM Check Ollama
ollama --version >nul 2>&1
if errorlevel 1 (
  echo ⚠️  Ollama not found. Download from: https://ollama.com
  echo    After installing, re-run this script.
  pause & exit /b 1
)
echo ✅ Ollama found

REM Start Ollama if not running
curl -sf http://localhost:11434/api/tags >nul 2>&1
if errorlevel 1 (
  echo 🚀 Starting Ollama server...
  start /B ollama serve
  timeout /t 4 /nobreak >nul
)
echo ✅ Ollama server ready

REM Pull models
set CHAT_MODEL=%OLLAMA_CHAT_MODEL%
if "%CHAT_MODEL%"=="" set CHAT_MODEL=llama3.2
set VISION_MODEL=%OLLAMA_VISION_MODEL%
if "%VISION_MODEL%"=="" set VISION_MODEL=llava

echo 📥 Ensuring models are downloaded...
ollama pull %CHAT_MODEL%
ollama pull %VISION_MODEL%
echo ✅ Models ready

REM Virtual env
if not exist "venv" (
  echo 📦 Creating virtual environment...
  python -m venv venv
)
call venv\Scripts\activate.bat

echo 📦 Installing dependencies...
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo ✅ Dependencies ready

REM Create dirs
if not exist "uploads"      mkdir uploads
if not exist "chroma_db"    mkdir chroma_db
if not exist "chat_history" mkdir chat_history

REM Start backend
echo.
echo 🚀 Starting backend on http://localhost:8000...
cd backend
set OLLAMA_CHAT_MODEL=%CHAT_MODEL%
set OLLAMA_VISION_MODEL=%VISION_MODEL%
start /B python server.py
cd ..
timeout /t 5 /nobreak >nul
echo ✅ Backend started

REM Open frontend
echo 🌐 Opening frontend...
start "" "%~dp0frontend\index.html"

echo.
echo ═══════════════════════════════════════════════════
echo   ✅ Intellidoc is running — 100%% local!
echo.
echo   🤖 Chat model:   %CHAT_MODEL%
echo   🖼️  Vision model: %VISION_MODEL%
echo   🔌 Ollama:       http://localhost:11434
echo   🔌 Backend API:  http://localhost:8000
echo ═══════════════════════════════════════════════════
echo.
echo Press any key to stop all servers...
pause >nul
taskkill /f /im python.exe >nul 2>&1
echo Stopped.
