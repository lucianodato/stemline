#!/usr/bin/env bash
# Create the isolated Python 3.12 runtime used by Stemline's MLX worker.
# Requires uv (https://docs.astral.sh/uv/). Everything is kept inside the repo:
# .venv for packages and .cache for uv's download cache / managed Python.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required. Install it with: brew install uv" >&2
    exit 1
fi

export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$ROOT/.cache/python}"
export UV_PYTHON_DOWNLOADS="${UV_PYTHON_DOWNLOADS:-automatic}"

echo "Creating .venv with CPython 3.12 ..."
uv venv --allow-existing --python 3.12 "$ROOT/.venv"
echo "Installing the minimal worker dependencies (MLX, PyTorch unpickler, audio I/O) ..."
uv pip install --python "$ROOT/.venv/bin/python" -r "$ROOT/backend/requirements-worker.txt"
echo "Backend runtime ready:"
"$ROOT/.venv/bin/python" "$ROOT/backend/stemline_worker.py" --version
