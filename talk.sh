#!/bin/bash
# Talk launcher — NO venv activation needed, ever.
# It calls the venv's Python by its full path, so it works from any
# terminal, activated or not. If .venv doesn't exist in THIS folder
# (e.g. you just extracted a fresh zip — .venv never travels in the zip),
# it bootstraps everything itself: Python 3.12 venv + all deps.
# Usage:  bash talk.sh                 (hands-free VAD mode)
#         bash talk.sh --mode ptt      (push-to-talk)
cd "$(dirname "$0")"

PY=".venv/bin/python"

# --- bootstrap .venv if missing or built with the wrong Python ---
if [ ! -x "$PY" ] || ! "$PY" -c 'import sys; exit(0 if sys.version_info[:2]==(3,12) else 1)' 2>/dev/null; then
  echo "Setting up .venv in this folder (one time per folder)..."
  BREW_PY="$(brew --prefix python@3.12 2>/dev/null)/bin/python3.12"
  if [ ! -x "$BREW_PY" ]; then
    echo "Installing Python 3.12 (Kokoro does not support Python 3.13+)..."
    brew install python@3.12
    BREW_PY="$(brew --prefix python@3.12)/bin/python3.12"
  fi
  brew list portaudio >/dev/null 2>&1 || brew install portaudio
  rm -rf .venv
  "$BREW_PY" -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt
  touch .venv/.kokoro-tried
  .venv/bin/pip install -q -r requirements-kokoro.txt 2>/dev/null || echo "Kokoro unavailable — TTS will use macOS say."
fi

# --- self-heal: install any core deps missing from an existing venv ---
if ! "$PY" -c "import faster_whisper, sounddevice, numpy" 2>/dev/null; then
  echo "Installing missing voice deps into .venv..."
  .venv/bin/pip install -q -r requirements.txt
fi
# Kokoro: skip entirely if it imports; try at most once per venv if not.
if "$PY" -c "import kokoro" 2>/dev/null; then
  : # already installed — do nothing, no pip call at all
elif [ ! -f .venv/.kokoro-tried ]; then
  touch .venv/.kokoro-tried
  .venv/bin/pip install -q -r requirements-kokoro.txt 2>/dev/null || echo "Kokoro unavailable — TTS will use macOS say."
fi

# --- Ollama must be up (detached, survives this terminal) ---
if ! curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "Starting Ollama detached..."
  nohup ollama serve >/tmp/ollama.log 2>&1 &
  disown || true
  sleep 3
fi

exec "$PY" voice_demo.py "$@"
