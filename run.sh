#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"
LOCAL_LIB="$ROOT/.python-lib"
MODE_FILE="$ROOT/.install-mode"

python_cmd() {
  if [ -x "$VENV/bin/python" ]; then
    echo "$VENV/bin/python"
  else
    echo "python3"
  fi
}

python_env() {
  if [ -d "$LOCAL_LIB" ] && [ -f "$MODE_FILE" ] && [ "$(cat "$MODE_FILE")" = "local-lib" ]; then
    echo "PYTHONPATH=$LOCAL_LIB${PYTHONPATH:+:$PYTHONPATH}"
  fi
}

run_python() {
  local py
  py="$(python_cmd)"
  if [ -n "$(python_env)" ]; then
    env PYTHONPATH="$LOCAL_LIB${PYTHONPATH:+:$PYTHONPATH}" "$py" "$ROOT/clawbot8.py" "$@"
  else
    "$py" "$ROOT/clawbot8.py" "$@"
  fi
}

if ! run_python --help >/dev/null 2>&1; then
  echo "Dependencies not installed — running setup ..."
  "$ROOT/setup.sh"
fi

if ! run_python --help >/dev/null 2>&1; then
  echo "Setup failed. See messages above."
  exit 1
fi

# API key is optional for local/private OpenAI-compatible endpoints.
if [ -z "${OPENROUTER_API_KEY:-}${OPENAI_API_KEY:-}${ANTHROPIC_API_KEY:-}" ] && [ ! -f "$ROOT/.env" ]; then
  echo "Note: no API key found in environment or $ROOT/.env."
  echo "  - Required for OpenRouter / OpenAI / Anthropic."
  echo "  - Optional for local endpoints: use --api-base http://host:port"
  echo
fi

run_python "$@"
