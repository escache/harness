#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"
LOCAL_LIB="$ROOT/.python-lib"
MODE_FILE="$ROOT/.install-mode"

pyver() {
  python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")'
}

PYVER="$(pyver)"

install_into_venv() {
  "$1" -m pip install --upgrade pip
  "$1" -m pip install -r "$ROOT/requirements.txt"
  echo "venv" > "$MODE_FILE"
}

install_into_local_lib() {
  echo "Installing dependencies into $LOCAL_LIB (no venv) ..."
  mkdir -p "$LOCAL_LIB"
  if ! python3 -m pip install --upgrade pip --target "$LOCAL_LIB" 2>/dev/null; then
    python3 -m pip install --upgrade pip --user 2>/dev/null || true
  fi
  python3 -m pip install -r "$ROOT/requirements.txt" --target "$LOCAL_LIB"
  echo "local-lib" > "$MODE_FILE"
}

try_create_venv() {
  if [ -x "$VENV/bin/python" ]; then
    return 0
  fi
  echo "Creating virtual environment in .venv ..."
  if python3 -m venv "$VENV" 2>/dev/null; then
    return 0
  fi
  rm -rf "$VENV"
  return 1
}

try_virtualenv_package() {
  echo "venv module failed — trying virtualenv ..."
  if python3 -m pip install --user virtualenv 2>/dev/null \
    || python3 -m pip install --user virtualenv --break-system-packages 2>/dev/null; then
    if python3 -m virtualenv "$VENV" 2>/dev/null; then
      return 0
    fi
  fi
  rm -rf "$VENV"
  return 1
}

try_uv_venv() {
  if command -v uv >/dev/null 2>&1; then
    echo "Trying uv venv ..."
    uv venv "$VENV" && return 0
    rm -rf "$VENV"
  fi
  return 1
}

print_apt_hints() {
  echo
  echo "Could not create a virtual environment on this system."
  echo "Try one of these (pick what matches your OS):"
  echo "  sudo apt install python${PYVER}-venv"
  echo "  sudo apt install python3-venv"
  echo "  sudo dnf install python3-virtualenv"
  echo "  sudo pacman -S python-virtualenv"
  echo
  echo "Or install uv (works without apt venv packages):"
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
  echo "  uv venv .venv && uv pip install -r requirements.txt"
  echo
}

# --- main ---

if [ -x "$VENV/bin/python" ]; then
  echo "Using existing .venv"
  install_into_venv "$VENV/bin/python"
elif try_create_venv || try_virtualenv_package || try_uv_venv; then
  install_into_venv "$VENV/bin/python"
else
  print_apt_hints
  echo "Falling back to local project install (no venv) ..."
  install_into_local_lib
fi

echo
echo "Setup complete. Run Clawbot8 with:"
echo "  ./run.sh"
echo
if [ -f "$MODE_FILE" ] && [ "$(cat "$MODE_FILE")" = "venv" ]; then
  echo "Or:"
  echo "  .venv/bin/python clawbot8.py"
else
  echo "Or:"
  echo "  PYTHONPATH=$LOCAL_LIB python3 clawbot8.py"
fi
