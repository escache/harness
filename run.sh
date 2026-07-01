#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"

if [ ! -x "$VENV/bin/python" ]; then
  echo "Virtual environment not found. Run ./setup.sh first."
  exit 1
fi

exec "$VENV/bin/python" "$ROOT/clawbot8.py" "$@"
