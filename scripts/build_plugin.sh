#!/usr/bin/env bash
# Configure and build Stemline's AU and VST3 ARA bundles and standalone
# desktop app (Release, Ninja).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${STEMLINE_BUILD_DIR:-$ROOT/build}"
ARA_DIR="${STEMLINE_ARA_SDK_DIR:-$ROOT/vendor/ARA_SDK}"

if [[ ! -f "$ARA_DIR/ARA_API/ARAInterface.h" ]]; then
    echo "ARA SDK missing. Run scripts/bootstrap_sources.sh first." >&2
    exit 1
fi
if ! command -v cmake >/dev/null 2>&1; then
    echo "CMake 3.22 or newer is required (brew install cmake ninja)." >&2
    exit 1
fi

CONFIGURE_ARGS=(
    -S "$ROOT"
    -B "$BUILD_DIR"
    -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    -DSTEMLINE_ARA_SDK_DIR="$ARA_DIR"
)

# Optional offline/fast path when JUCE 8.0.15 is already available locally.
if [[ -n "${JUCE_SOURCE_DIR:-}" ]]; then
    CONFIGURE_ARGS+=("-DFETCHCONTENT_SOURCE_DIR_JUCE=$JUCE_SOURCE_DIR")
fi

# Optional opt-in: build the fast native engine tests alongside the plug-in
# (used by CI and release packaging). Off by default, matching CMake.
case "${STEMLINE_BUILD_TESTS:-OFF}" in
    1|ON|on|true|TRUE|True) CONFIGURE_ARGS+=("-DSTEMLINE_BUILD_TESTS=ON") ;;
    0|OFF|off|false|FALSE|False|"") ;;
    *)
        echo "STEMLINE_BUILD_TESTS must be ON/1/true or OFF/0/false (got '${STEMLINE_BUILD_TESTS}')." >&2
        exit 1
        ;;
esac

# Optional extra CMake arguments, split on shell whitespace (no quoting):
#   STEMLINE_EXTRA_CMAKE_ARGS="-DCMAKE_OSX_DEPLOYMENT_TARGET=13.0" scripts/build_plugin.sh
if [[ -n "${STEMLINE_EXTRA_CMAKE_ARGS:-}" ]]; then
    # shellcheck disable=SC2206 # intentional word splitting of user-supplied flags
    EXTRA_CMAKE_ARGS=(${STEMLINE_EXTRA_CMAKE_ARGS})
    CONFIGURE_ARGS+=("${EXTRA_CMAKE_ARGS[@]}")
fi

cmake "${CONFIGURE_ARGS[@]}"
cmake --build "$BUILD_DIR" --parallel "${STEMLINE_BUILD_JOBS:-6}"

# JUCE's Ninja build linker-signs the AU executable but does not seal the
# .component bundle metadata (and auval rejects that). Seal both bundles with
# an ad-hoc signature for local testing. Set STEMLINE_CODESIGN_IDENTITY to a
# "Developer ID Application: ..." identity for distribution; that path also
# enables the hardened runtime and a secure timestamp so the bundles can be
# notarized later. Signing alone is not notarization.
CODESIGN_IDENTITY="${STEMLINE_CODESIGN_IDENTITY:--}"
if [[ -z "$CODESIGN_IDENTITY" ]]; then
    CODESIGN_IDENTITY="-"
fi
AU_BUNDLE="$BUILD_DIR/Stemline_artefacts/Release/AU/Stemline.component"
VST3_BUNDLE="$BUILD_DIR/Stemline_artefacts/Release/VST3/Stemline.vst3"
CODESIGN_ARGS=(--force --deep --sign "$CODESIGN_IDENTITY")
if [[ "$CODESIGN_IDENTITY" != "-" ]]; then
    CODESIGN_ARGS+=(--options runtime --timestamp)
fi
/usr/bin/codesign "${CODESIGN_ARGS[@]}" "$AU_BUNDLE"
/usr/bin/codesign "${CODESIGN_ARGS[@]}" "$VST3_BUNDLE"

APP_BUNDLE="$BUILD_DIR/StemlineDesktop_artefacts/Release/Stemline.app"
if [[ -d "$APP_BUNDLE" ]]; then
    /usr/bin/codesign "${CODESIGN_ARGS[@]}" "$APP_BUNDLE"
fi

echo
echo "Built:"
echo "  $AU_BUNDLE"
echo "  $VST3_BUNDLE"
if [[ -d "$APP_BUNDLE" ]]; then
    echo "  $APP_BUNDLE"
fi
echo "Install for this user with: scripts/install_local.sh"
