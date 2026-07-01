#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"

if ! python3 -c 'import venv' 2>/dev/null; then
  echo "python3-venv is required. Install it with:"
  echo "  sudo apt install python3-venv python3-full"
  exit 1
fi

if [ ! -d "$VENV" ]; then
  echo "Creating virtual environment in .venv ..."
  if ! python3 -m venv "$VENV"; then
    echo
    echo "Failed to create venv. On Debian/Ubuntu install:"
    echo "  sudo apt install python3-venv python3-full"
    exit 1
  fi
fi

echo "Installing dependencies ..."
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install -r "$ROOT/requirements.txt"

echo
echo "Setup complete. Run Clawbot8 with:"
echo "  ./run.sh"
echo "or:"
echo "  .venv/bin/python clawbot8.py"
