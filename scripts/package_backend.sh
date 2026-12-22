#!/usr/bin/env bash
# Build Stemline's relocatable Metal backend from pinned dependencies.
#
# The result is a self-contained directory: a standalone CPython distribution,
# its site-packages, the worker and the patched MSST fork. It does not read or
# symlink into the checkout's .venv, uv cache or vendor directory at runtime.
# install_local.sh copies this directory to Application Support.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${STEMLINE_BUILD_DIR:-$ROOT/build}"
STAGE="$BUILD_DIR/StemlineRuntime"
PY_VERSION="3.12.12"
PY_SRC="${STEMLINE_PYTHON_DIST:-$ROOT/.cache/python/cpython-$PY_VERSION-macos-aarch64-none}"

if [[ ! -x "$PY_SRC/bin/python3.12" ]]; then
    echo "Missing standalone CPython $PY_VERSION at $PY_SRC." >&2
    echo "Run scripts/bootstrap_backend.sh once while online, or set STEMLINE_PYTHON_DIST to a python-build-standalone extraction." >&2
    exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required to resolve the pinned worker lock file. Install it with: brew install uv" >&2
    exit 1
fi

echo "Staging relocatable backend in $STAGE ..."
rm -rf "$STAGE"
mkdir -p "$STAGE/app"

# Copy the real standalone tree (not the cache's convenience symlink). Python
# locates its stdlib relative to its executable. Internal symlinks stay intact.
cp -R "$PY_SRC" "$STAGE/python"
cp "$ROOT/backend/stemline_worker.py" "$STAGE/app/stemline_worker.py"
/usr/bin/rsync -a --exclude '.git' "$ROOT/vendor/Music-Source-Separation-Training/" "$STAGE/app/msst/"

export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.cache/uv}"
export UV_PYTHON_DOWNLOADS="${UV_PYTHON_DOWNLOADS:-never}"
echo "Installing pinned worker packages into the staged runtime ..."
uv pip install \
    --python "$STAGE/python/bin/python3.12" \
    --target "$STAGE/app/site-packages" \
    --requirements "$ROOT/backend/requirements-worker.lock.txt" \
    --link-mode copy \
    --no-compile \
    --quiet

"$STAGE/python/bin/python3.12" - "$STAGE" "$ROOT" <<'PY'
import json
import sys
from pathlib import Path

stage = Path(sys.argv[1])
root = Path(sys.argv[2])
sys.path.insert(0, str(stage / "app" / "site-packages"))
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

manifest = {
    "schema": 1,
    "name": "Stemline Metal Runtime",
    "version": "0.3.0",
    "python": sys.version.split()[0],
    "platform": "darwin-arm64",
    "mlx": "0.33.0",
    "numpy": np.__version__,
    "soundfile": sf.__version__,
    "packages": (root / "backend" / "requirements-worker.lock.txt").read_text().splitlines(),
}
(stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print("Runtime manifest:", manifest["name"], manifest["version"], "Python", manifest["python"])
print("Native MLX runtime is importable from the staged copy.")
PY

echo "Packaged backend ready: $STAGE"
du -sh "$STAGE"
