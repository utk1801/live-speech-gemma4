#!/bin/bash
# Mock Interviewer launcher — same rules as talk.sh: no venv activation
# needed, self-heals missing deps, starts Ollama detached, tries Kokoro
# at most once per venv.
# Usage:  bash interview.sh                 (voice, 5 questions)
#         bash interview.sh --mode ptt      (push-to-talk)
#         bash interview.sh --questions 2   (quick test)
#         bash interview.sh --text          (type answers)
cd "$(dirname "$0")"
PY=".venv/bin/python"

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

if ! "$PY" -c "import faster_whisper, sounddevice, numpy" 2>/dev/null; then
  echo "Installing missing voice deps into .venv..."
  .venv/bin/pip install -q -r requirements.txt
fi
if ! "$PY" -c "import kokoro" 2>/dev/null && [ ! -f .venv/.kokoro-tried ]; then
  touch .venv/.kokoro-tried
  .venv/bin/pip install -q -r requirements-kokoro.txt 2>/dev/null || echo "Kokoro unavailable — TTS will use macOS say."
fi

if ! curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "Starting Ollama detached..."
  nohup ollama serve >/tmp/ollama.log 2>&1 &
  disown || true
  sleep 3
fi

exec "$PY" interview.py "$@"
