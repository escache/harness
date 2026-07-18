#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"

if [ ! -x "$VENV/bin/python" ]; then
  echo "Virtual environment not found — running setup ..."
  "$ROOT/setup.sh"
fi

if [ -z "${OPENROUTER_API_KEY:-}" ] && [ ! -f "$ROOT/.env" ]; then
  echo "Warning: no API key found."
  echo "Create $ROOT/.env with:"
  echo "  OPENROUTER_API_KEY=sk-or-v1-..."
  echo
fi

exec "$VENV/bin/python" "$ROOT/clawbot8.py" "$@"
