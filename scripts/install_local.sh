#!/usr/bin/env bash
# Install only Stemline's built bundles into the current user's plug-in folders.
# No sudo is needed. Existing Stemline bundles are replaced; other plug-ins are
# not touched.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${STEMLINE_BUILD_DIR:-$ROOT/build}"
AU_SRC="$BUILD_DIR/Stemline_artefacts/Release/AU/Stemline.component"
VST_SRC="$BUILD_DIR/Stemline_artefacts/Release/VST3/Stemline.vst3"
AU_DST="$HOME/Library/Audio/Plug-Ins/Components/Stemline.component"
VST_DST="$HOME/Library/Audio/Plug-Ins/VST3/Stemline.vst3"
RUNTIME_SRC="$BUILD_DIR/StemlineRuntime"
# All catalog models now have native backends and converted weights.
# Keep the Python worker opt-in for development diagnostics only.
NATIVE_ONLY="${STEMLINE_NATIVE_ONLY:-1}"
DATA_DIR="${STEMLINE_DATA_DIR:-$HOME/Library/Application Support/Stemline}"
RUNTIME_DST="$DATA_DIR/runtime"

for src in "$AU_SRC" "$VST_SRC"; do
    if [[ ! -d "$src" ]]; then
        echo "Missing build product: $src. Run scripts/build_plugin.sh first." >&2
        exit 1
    fi
done

if [[ "$NATIVE_ONLY" == "1" || "$NATIVE_ONLY" == "true" ]]; then
    if [[ ! -x "$BUILD_DIR/native/bin/stemline-mlx-native" || ! -f "$BUILD_DIR/native/lib/mlx.metallib" ]]; then
        echo "Missing native helper payload. Run scripts/build_native_mlx.sh first." >&2
        exit 1
    fi
else
    if [[ ! -x "$RUNTIME_SRC/python/bin/python3.12" || ! -f "$RUNTIME_SRC/app/stemline_worker.py" ]]; then
        echo "Missing packaged backend: $RUNTIME_SRC. Run scripts/package_backend.sh first." >&2
        exit 1
    fi
fi

mkdir -p "$(dirname "$AU_DST")" "$(dirname "$VST_DST")"
rm -rf "$AU_DST" "$VST_DST"
cp -R "$AU_SRC" "$AU_DST"
cp -R "$VST_SRC" "$VST_DST"

APP_SRC="$BUILD_DIR/StemlineDesktop_artefacts/Release/Stemline.app"
APP_DST="$HOME/Applications/Stemline.app"
if [[ -d "$APP_SRC" ]]; then
    mkdir -p "$(dirname "$APP_DST")"
    rm -rf "$APP_DST"
    cp -R "$APP_SRC" "$APP_DST"
fi

# Install the runtime as an independent copy in Application Support. The
# plug-in never reads the checkout, its .venv, or uv's cache. APFS cloning is
# fast and copy-on-write; other filesystems fall back to a regular copy.
mkdir -p "$DATA_DIR"
rm -rf "$RUNTIME_DST.new"
if [[ "$NATIVE_ONLY" == "1" || "$NATIVE_ONLY" == "true" ]]; then
    mkdir -p "$RUNTIME_DST.new/app/native"
    cp -R "$BUILD_DIR/native/bin" "$RUNTIME_DST.new/app/native/bin"
    cp -R "$BUILD_DIR/native/lib" "$RUNTIME_DST.new/app/native/lib"
    if [[ -f "$BUILD_DIR/StemlineNativeRuntime/manifest.json" ]]; then
        cp "$BUILD_DIR/StemlineNativeRuntime/manifest.json" "$RUNTIME_DST.new/manifest.json"
    fi
    if [[ -d "$BUILD_DIR/StemlineNativeRuntime/licenses" ]]; then
        cp -R "$BUILD_DIR/StemlineNativeRuntime/licenses" "$RUNTIME_DST.new/licenses"
    else
        mkdir -p "$RUNTIME_DST.new/licenses"
        cp "$ROOT/resources/licenses/"*.txt "$RUNTIME_DST.new/licenses/"
        cp "$ROOT/NOTICE" "$RUNTIME_DST.new/licenses/Stemline-NOTICE.txt"
        cp "$ROOT/THIRD_PARTY_NOTICES.md" "$RUNTIME_DST.new/licenses/THIRD_PARTY_NOTICES.md"
    fi
    echo "  Native-only install: Python interpreter/packages are not copied"
else
    if ! cp -cR "$RUNTIME_SRC" "$RUNTIME_DST.new" 2>/dev/null; then
        cp -R "$RUNTIME_SRC" "$RUNTIME_DST.new"
    fi
fi
# Keep Stemline's own AGPLv3 licence and third-party attributions with every
# installed runtime, including runtimes staged before the licence existed.
mkdir -p "$RUNTIME_DST.new/licenses"
cp "$ROOT/LICENSE" "$RUNTIME_DST.new/licenses/Stemline-AGPL-3.0.txt"
cp "$ROOT/NOTICE" "$RUNTIME_DST.new/licenses/Stemline-NOTICE.txt"
cp "$ROOT/THIRD_PARTY_NOTICES.md" "$RUNTIME_DST.new/licenses/THIRD_PARTY_NOTICES.md"
if [[ -d "$RUNTIME_DST" ]]; then
    rm -rf "$RUNTIME_DST.old"
    mv "$RUNTIME_DST" "$RUNTIME_DST.old"
fi
mv "$RUNTIME_DST.new" "$RUNTIME_DST"
rm -rf "$RUNTIME_DST.old"

# Native MLX helpers (BS-RoFormer, SCNet, HTDemucs, MDX23C and MelBand
# restoration). They are independent of Python and use their own relative MLX
# dylibs/Metal library.
if [[ -x "$BUILD_DIR/native/bin/stemline-mlx-native" && -f "$BUILD_DIR/native/lib/mlx.metallib" ]]; then
    mkdir -p "$RUNTIME_DST/app/native"
    rm -rf "$RUNTIME_DST/app/native/bin" "$RUNTIME_DST/app/native/lib"
    cp -R "$BUILD_DIR/native/bin" "$RUNTIME_DST/app/native/bin"
    cp -R "$BUILD_DIR/native/lib" "$RUNTIME_DST/app/native/lib"
    echo "  Native MLX helper binaries installed in runtime/app/native"
fi
# Converted native weights are intentionally NOT copied from the developer
# build. The installed stemline-model-convert helper creates native.safetensors
# locally after the app downloads and verifies an original checkpoint. This
# keeps Stemline's distribution free of converted model artifacts.
rm -f "$DATA_DIR/models/htdemucs-4/htdemucs-native-f16.ggml"

echo "Installed:"
echo "  $AU_DST"
echo "  $VST_DST"
if [[ -d "$APP_DST" ]]; then
    echo "  $APP_DST  (standalone desktop app)"
fi
echo "  $RUNTIME_DST  ($([[ "$NATIVE_ONLY" == "1" || "$NATIVE_ONLY" == "true" ]] && echo 'native-only backend: BS-RoFormer, SCNet, HTDemucs, MDX23C DrumSep and MelBand De-Reverb/De-Noise on native MLX Metal' || echo 'self-contained native + optional Python backend'))"
echo "Restart REAPER (or rescan plug-ins) before inserting the new build."
