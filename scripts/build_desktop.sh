#!/usr/bin/env bash
# Configure and build Stemline's AU/VST3 bundles and standalone desktop app
# (Release, Ninja). The desktop app is also built by scripts/build_plugin.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${STEMLINE_BUILD_DIR:-$ROOT/build}"
JUCE_SOURCE_DIR="${JUCE_SOURCE_DIR:-}"

CONFIGURE_ARGS=(
    -S "$ROOT"
    -B "$BUILD_DIR"
    -G Ninja
    -DCMAKE_BUILD_TYPE=Release
)
if [[ -n "$JUCE_SOURCE_DIR" ]]; then
    CONFIGURE_ARGS+=("-DFETCHCONTENT_SOURCE_DIR_JUCE=$JUCE_SOURCE_DIR")
fi
if [[ -n "${STEMLINE_EXTRA_CMAKE_ARGS:-}" ]]; then
    # shellcheck disable=SC2206 # intentional word splitting of user flags
    EXTRA=(${STEMLINE_EXTRA_CMAKE_ARGS})
    CONFIGURE_ARGS+=("${EXTRA[@]}")
fi

cmake "${CONFIGURE_ARGS[@]}"
cmake --build "$BUILD_DIR" --target StemlineDesktop --parallel "${STEMLINE_BUILD_JOBS:-6}"

APP="$BUILD_DIR/StemlineDesktop_artefacts/Release/Stemline.app"
CODESIGN_IDENTITY="${STEMLINE_CODESIGN_IDENTITY:--}"
CODESIGN_ARGS=(--force --deep --sign "$CODESIGN_IDENTITY")
if [[ "$CODESIGN_IDENTITY" != "-" ]]; then
    CODESIGN_ARGS+=(--options runtime --timestamp)
fi
/usr/bin/codesign "${CODESIGN_ARGS[@]}" "$APP"
echo "Built desktop app: $APP"
echo "Install for this user with: scripts/install_local.sh"
