#!/usr/bin/env bash
# Stage the native-only Stemline MLX runtime artifact. It contains no Python
# interpreter, site-packages, Torch, or Python audio stack. Model weights are
# installed separately under Application Support/Stemline/models.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${STEMLINE_BUILD_DIR:-$ROOT/build}"
NATIVE_BIN="$BUILD_DIR/native/bin/stemline-mlx-native"
NATIVE_LIB="$BUILD_DIR/native/lib"
OUT="${STEMLINE_NATIVE_RUNTIME_OUT:-$BUILD_DIR/StemlineNativeRuntime}"

if [[ ! -x "$NATIVE_BIN" || ! -f "$NATIVE_LIB/mlx.metallib" || ! -f "$NATIVE_LIB/libmlx.dylib" ]]; then
    echo "Missing native helper/lib payload. Run scripts/build_native_mlx.sh first." >&2
    exit 1
fi
if [[ ! -f "$ROOT/LICENSE" || ! -f "$ROOT/NOTICE" || ! -f "$ROOT/THIRD_PARTY_NOTICES.md" ]]; then
    echo "Missing root LICENSE, NOTICE or THIRD_PARTY_NOTICES.md; the runtime cannot be staged without Stemline's AGPLv3 licence, copyright notice and attributions." >&2
    exit 1
fi

# OUT is a dedicated build artifact directory.
rm -rf "$OUT"
mkdir -p "$OUT/bin" "$OUT/lib"
cp "$NATIVE_BIN" "$OUT/bin/stemline-mlx-native"
if [[ -x "$BUILD_DIR/native/bin/stemline-mlx-mdx23c" ]]; then
    cp "$BUILD_DIR/native/bin/stemline-mlx-mdx23c" "$OUT/bin/stemline-mlx-mdx23c"
fi
if [[ -x "$BUILD_DIR/native/bin/stemline-mlx-melband" ]]; then
    cp "$BUILD_DIR/native/bin/stemline-mlx-melband" "$OUT/bin/stemline-mlx-melband"
fi
if [[ -x "$BUILD_DIR/native/bin/stemline-mlx-scnet" ]]; then
    cp "$BUILD_DIR/native/bin/stemline-mlx-scnet" "$OUT/bin/stemline-mlx-scnet"
fi
if [[ -x "$BUILD_DIR/native/bin/stemline-mlx-htdemucs" ]]; then
    cp "$BUILD_DIR/native/bin/stemline-mlx-htdemucs" "$OUT/bin/stemline-mlx-htdemucs"
fi
if [[ -x "$BUILD_DIR/native/bin/stemline-model-convert" ]]; then
    cp "$BUILD_DIR/native/bin/stemline-model-convert" "$OUT/bin/stemline-model-convert"
fi
cp "$NATIVE_LIB/libmlx.dylib" "$NATIVE_LIB/libjaccl.dylib" "$NATIVE_LIB/mlx.metallib" "$OUT/lib/"
# Keep Stemline's own AGPLv3 licence, attribution and third-party licence texts
# with the redistributable native payload. install_local.sh and build_pkg.sh
# use the same "Stemline-AGPL-3.0.txt" name. Model weights are deliberately not
# part of this archive.
mkdir -p "$OUT/licenses"
cp "$ROOT/resources/licenses/"*.txt "$OUT/licenses/"
cp "$ROOT/LICENSE" "$OUT/licenses/Stemline-AGPL-3.0.txt"
cp "$ROOT/NOTICE" "$OUT/licenses/Stemline-NOTICE.txt"
cp "$ROOT/THIRD_PARTY_NOTICES.md" "$OUT/licenses/THIRD_PARTY_NOTICES.md"
cat > "$OUT/manifest.json" <<'JSON'
{
  "schema": 1,
  "name": "Stemline Native MLX Runtime",
  "version": "0.4.0-native",
  "architecture": "arm64-apple-darwin",
  "mlxVersion": "0.33.0",
  "pythonRequired": false,
  "models": ["bs-roformer-vocals", "bs-roformer-4", "scnet-small", "htdemucs-4", "mdx23c-drumsep", "melband-dereverb", "melband-denoise"]
}
JSON
echo "Native-only runtime staged at $OUT"
du -sh "$OUT" "$OUT/bin/stemline-mlx-native" "$OUT/lib"
