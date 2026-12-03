#!/bin/bash
# One-time setup + run, on your Mac. Usage:  bash run.sh
# Fixed 2026-12-02: Kokoro 0.9.x requires Python >=3.10,<3.13, so this
# script now pins Python 3.12 and makes the Kokoro install optional.
set -e
cd "$(dirname "$0")"

command -v ollama >/dev/null || { echo "Install Ollama first: https://ollama.com"; exit 1; }
ollama list | grep -q "gemma4" || { echo "gemma4:latest not found in ollama list"; exit 1; }

# --- Python 3.12 (not the system/default python3 if that's 3.13+) ---
PY="$(brew --prefix python@3.12 2>/dev/null)/bin/python3.12"
if [ ! -x "$PY" ]; then
  echo "Installing Python 3.12 (Kokoro does not support Python 3.13+)..."
  brew install python@3.12
  PY="$(brew --prefix python@3.12)/bin/python3.12"
fi
echo "Using: $PY ($($PY --version))"

# PortAudio is needed by sounddevice
brew list portaudio >/dev/null 2>&1 || brew install portaudio

# --- venv: rebuild it if it was created with the wrong Python ---
if [ -d .venv ] && ! .venv/bin/python -c 'import sys; exit(0 if sys.version_info[:2]==(3,12) else 1)' 2>/dev/null; then
  echo "Existing .venv is not Python 3.12 — rebuilding it..."
  rm -rf .venv
fi
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
# Old pip cache entries (written by the previous Python/pip) fail to
# deserialize after the 3.13 -> 3.12 switch. Purge only ONCE per venv
# (marker file) — purging every run destroyed the cache's usefulness
# and made every launch look like a full reinstall.
if [ ! -f .venv/.cache-purged ]; then
  pip cache purge >/dev/null 2>&1 || true
  touch .venv/.cache-purged
fi
# Core deps: pip install is a no-op check when already satisfied.
pip install -q -r requirements.txt

# Kokoro is optional. Only install it if it doesn't already import,
# and only TRY once per venv (marker file) — if its import keeps
# failing, don't retry (and re-download) on every launch; the demo
# falls back to macOS `say`.
if .venv/bin/python -c "import kokoro" 2>/dev/null; then
  echo "Kokoro: already installed, skipping."
elif [ -f .venv/.kokoro-tried ]; then
  echo "Kokoro: tried before and unavailable — using macOS say for TTS."
else
  echo "Installing optional Kokoro TTS (one time)..."
  touch .venv/.kokoro-tried
  pip install -q -r requirements-kokoro.txt || echo "⚠️  Kokoro install failed — demo will use macOS say for TTS instead."
fi

# Make sure Ollama is serving. Start it DETACHED (nohup + disown, log to
# /tmp/ollama.log) so it survives this terminal/script being killed —
# previously `ollama serve &` was a child of this script and died with it.
if ! curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "Starting Ollama detached (log: /tmp/ollama.log)..."
  nohup ollama serve >/tmp/ollama.log 2>&1 &
  disown || true
  for i in 1 2 3 4 5 6 7 8 9 10; do
    curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && break
    sleep 1
  done
fi

echo ""
echo "Starting live speech demo — just talk, pause to finish your turn. Say 'quit' to exit."
python3 voice_demo.py "$@"
