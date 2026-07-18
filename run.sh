#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"
LOCAL_LIB="$ROOT/.python-lib"
MODE_FILE="$ROOT/.install-mode"

run_python() {
  if [ -x "$VENV/bin/python" ]; then
    exec "$VENV/bin/python" "$ROOT/clawbot8.py" "$@"
  fi
  if [ -d "$LOCAL_LIB" ] && [ -f "$MODE_FILE" ] && [ "$(cat "$MODE_FILE")" = "local-lib" ]; then
    exec env PYTHONPATH="$LOCAL_LIB${PYTHONPATH:+:$PYTHONPATH}" python3 "$ROOT/clawbot8.py" "$@"
  fi
  if python3 -c "import openai" 2>/dev/null; then
    exec python3 "$ROOT/clawbot8.py" "$@"
  fi
  return 1
}

if ! run_python --help >/dev/null 2>&1; then
  echo "Dependencies not installed — running setup ..."
  "$ROOT/setup.sh"
fi

if ! run_python --help >/dev/null 2>&1; then
  echo "Setup failed. See messages above."
  exit 1
fi

if [ -z "${OPENROUTER_API_KEY:-}" ] && [ ! -f "$ROOT/.env" ]; then
  echo "Warning: no API key found."
  echo "Create $ROOT/.env with:"
  echo "  OPENROUTER_API_KEY=sk-or-v1-..."
  echo
fi

run_python "$@"
