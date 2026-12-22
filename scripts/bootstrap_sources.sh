#!/usr/bin/env bash
# Fetch the two source dependencies that are too large to embed in this repo.
# Existing checkouts are left untouched.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARA_DIR="${STEMLINE_ARA_SDK_DIR:-$ROOT/vendor/ARA_SDK}"
FORK_DIR="${STEMLINE_MSST_PATH:-$ROOT/vendor/Music-Source-Separation-Training}"
FORK_COMMIT="ab0d74632b7acdaa691070c3f3a0a0ddc1461f99"
ARA_COMMIT="0005c532bb03eb210e7bb490329fc6d7ba1792c7"
FORK_PATCH="$ROOT/patches/msst-waveform-preview.patch"

if [[ ! -f "$ARA_DIR/ARA_API/ARAInterface.h" ]]; then
    echo "Fetching Celemony ARA SDK releases/2.3.0 into $ARA_DIR ..."
    mkdir -p "$(dirname "$ARA_DIR")"
    git clone --recursive --depth 1 --branch releases/2.3.0 \
        https://github.com/Celemony/ARA_SDK.git "$ARA_DIR"
    git -C "$ARA_DIR" checkout --detach "$ARA_COMMIT"
else
    echo "ARA SDK already present: $ARA_DIR"
fi

if [[ ! -f "$FORK_DIR/utils/mlx_engine.py" ]]; then
    echo "Fetching lucianodato/Music-Source-Separation-Training into $FORK_DIR ..."
    mkdir -p "$(dirname "$FORK_DIR")"
    git clone --depth 1 \
        https://github.com/lucianodato/Music-Source-Separation-Training.git "$FORK_DIR"
    git -C "$FORK_DIR" fetch --depth 1 origin "$FORK_COMMIT"
    git -C "$FORK_DIR" checkout --detach "$FORK_COMMIT"
else
    echo "MSST fork already present: $FORK_DIR"
fi

if [[ ! -f "$FORK_DIR/utils/mlx_engine.py" ]]; then
    echo "The MSST fork is missing utils/mlx_engine.py." >&2
    exit 1
fi

# The native helpers do not need this patch; it adds the optional partial
# waveform hook used by the developer-only Python reference worker. Apply it
# to a fresh pinned checkout and leave an already patched tree untouched.
if git -C "$FORK_DIR" apply --reverse --check "$FORK_PATCH" >/dev/null 2>&1; then
    echo "MSST waveform preview patch already applied: $FORK_DIR"
elif git -C "$FORK_DIR" apply --check "$FORK_PATCH" >/dev/null 2>&1; then
    git -C "$FORK_DIR" apply "$FORK_PATCH"
    echo "Applied optional MSST waveform preview patch"
else
    echo "Cannot apply $FORK_PATCH to $FORK_DIR; expected clean fork commit $FORK_COMMIT." >&2
    exit 1
fi

echo "Sources ready."
