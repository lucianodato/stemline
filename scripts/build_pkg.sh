#!/usr/bin/env bash
# Build Stemline's macOS installer package (.pkg) from already-built artifacts.
#
# Inputs (read-only; nothing in build/ is modified):
#   build/Stemline_artefacts/Release/AU/Stemline.component      (scripts/build_plugin.sh)
#   build/Stemline_artefacts/Release/VST3/Stemline.vst3         (scripts/build_plugin.sh)
#   build/StemlineDesktop_artefacts/Release/Stemline.app        (scripts/build_plugin.sh or build_desktop.sh)
#   build/StemlineNativeRuntime/                                (scripts/package_native_runtime.sh)
#
# Outputs (default dist/):
#   Stemline-<version>-macOS-arm64.pkg
#   Stemline-<version>-macOS-arm64.pkg.sha256
#
# The installer copies, system-wide:
#   /Library/Audio/Plug-Ins/Components/Stemline.component
#   /Library/Audio/Plug-Ins/VST3/Stemline.vst3
#   /Applications/Stemline.app
#   /Library/Application Support/Stemline/runtime/{app/native/{bin,lib},licenses,manifest.json}
#
# The shared runtime is always installed. The VST3 plug-in, Audio Unit plug-in
# and standalone desktop app are separate installer choices, all selected by
# default and each opt-outable in Installer's Customize view. The runtime
# package carries one postinstall (packaging/scripts/postinstall) that strips
# Gatekeeper quarantine flags from every installed payload path after the user
# authorises the unsigned installer. Source/AppPaths.cpp falls back to the
# system-wide runtime when no per-user runtime is present. Model weights are
# never staged into the package.
#
# The installer is unsigned by default. Set STEMLINE_INSTALLER_IDENTITY (or
# --identity) to a "Developer ID Installer: ..." identity to sign the product
# archive; the bundles are signed separately by scripts/build_plugin.sh.
# This script does not notarize anything. Without a Developer ID, macOS leaves
# Gatekeeper approval to each user on their own Mac; the postinstall only
# clears quarantine from files the authorised installer placed on disk.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${STEMLINE_BUILD_DIR:-$ROOT/build}"
DIST_DIR="${STEMLINE_DIST_DIR:-$ROOT/dist}"
VERSION="${STEMLINE_VERSION:-}"
INSTALLER_IDENTITY="${STEMLINE_INSTALLER_IDENTITY:-}"
SIGN_INSTALLER=1
KEEP_STAGING="${STEMLINE_KEEP_PKG_STAGING:-0}"

PRODUCT_ID="com.lucianodato.stemline"
RUNTIME_ID="com.lucianodato.stemline.runtime"
VST3_ID="com.lucianodato.stemline.vst3"
AU_ID="com.lucianodato.stemline.au"
STANDALONE_ID="com.lucianodato.stemline.standalone"
MIN_MACOS="15.0"
# Every helper built by scripts/build_native_mlx.sh must be present.
HELPERS=(
    stemline-mlx-native
    stemline-mlx-scnet
    stemline-mlx-htdemucs
    stemline-mlx-mdx23c
    stemline-mlx-melband
    stemline-model-convert
)

usage() {
    cat <<'EOF'
Usage: scripts/build_pkg.sh [options]

Build dist/Stemline-<version>-macOS-arm64.pkg and its .sha256 checksum from
existing Release build products. Run scripts/build_plugin.sh (which builds
the AU, VST3 and desktop app), scripts/build_native_mlx.sh and
scripts/package_native_runtime.sh first.

Options:
  --version <x.y.z>     Package version (default: CMake project version).
                        Must match the built bundles' CFBundleShortVersionString.
  --output-dir <dir>    Directory for the .pkg and .sha256 (default: dist/).
  --runtime-dir <dir>   Staged native runtime directory
                        (default: build/StemlineNativeRuntime).
  --identity <name>     "Developer ID Installer: ..." identity used by
                        productbuild to sign the .pkg. Defaults to
                        $STEMLINE_INSTALLER_IDENTITY; without it the installer
                        is unsigned.
  --no-sign             Never sign the installer, even if an identity is set.
  --keep-staging        Keep the temporary staging directory for inspection
                        (also STEMLINE_KEEP_PKG_STAGING=1).
  -h, --help            Show this help.

Environment:
  STEMLINE_BUILD_DIR           Build directory (default: <repo>/build).
  STEMLINE_VERSION             Same as --version.
  STEMLINE_DIST_DIR            Same as --output-dir.
  STEMLINE_NATIVE_RUNTIME_DIR  Same as --runtime-dir.
  STEMLINE_INSTALLER_IDENTITY  Same as --identity.
  STEMLINE_KEEP_PKG_STAGING=1  Same as --keep-staging.

Notes:
  * The package is built for Apple silicon only (hostArchitectures=arm64) and
    requires macOS 15.0 or later, matching the prebuilt helpers and MLX wheel.
  * It installs the native MLX runtime system-wide under /Library plus the
    optional AU, VST3 and standalone desktop app selected in Installer's
    Customize view (all three selected by default) and contains no model
    weights.
  * The package is unsigned by default, so each user approves it on their own
    Mac. Its postinstall clears Gatekeeper quarantine flags from the installed
    plug-ins and runtime.
  * --version is an override for automation; it cannot relabel bundles that
    were compiled with a different version.
EOF
}

die() { printf 'error: %s\n' "$*" >&2; exit 1; }
info() { printf '==> %s\n' "$*"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --version)
            [[ $# -ge 2 && -n "$2" ]] || die "--version requires a value"
            VERSION="$2"; shift 2 ;;
        --version=*)
            VERSION="${1#*=}"; shift ;;
        --output-dir)
            [[ $# -ge 2 && -n "$2" ]] || die "--output-dir requires a value"
            DIST_DIR="$2"; shift 2 ;;
        --output-dir=*)
            DIST_DIR="${1#*=}"; shift ;;
        --runtime-dir)
            [[ $# -ge 2 && -n "$2" ]] || die "--runtime-dir requires a value"
            RUNTIME_DIR="$2"; shift 2 ;;
        --runtime-dir=*)
            RUNTIME_DIR="${1#*=}"; shift ;;
        --identity)
            [[ $# -ge 2 && -n "$2" ]] || die "--identity requires a value"
            INSTALLER_IDENTITY="$2"; shift 2 ;;
        --identity=*)
            INSTALLER_IDENTITY="${1#*=}"; shift ;;
        --no-sign)
            SIGN_INSTALLER=0; shift ;;
        --keep-staging)
            KEEP_STAGING=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            usage >&2
            die "unknown argument: $1" ;;
    esac
done

# ---------------------------------------------------------------------------
# Host and tool checks
# ---------------------------------------------------------------------------
[[ "$(uname -s)" == "Darwin" ]] || die "macOS is required to build a .pkg installer (host is $(uname -s))."

for tool in /usr/bin/pkgbuild /usr/bin/productbuild /usr/sbin/pkgutil /usr/bin/ditto \
            /usr/bin/codesign /usr/bin/lipo /usr/bin/shasum /usr/bin/plutil \
            /usr/bin/xattr /usr/bin/du /usr/bin/awk /usr/bin/sed /usr/bin/find; do
    [[ -x "$tool" ]] || die "Required macOS tool not found: $tool"
done

# ---------------------------------------------------------------------------
# Resolve and validate inputs
# ---------------------------------------------------------------------------
[[ -d "$ROOT/packaging/resources" ]] || die "Missing installer resources: $ROOT/packaging/resources"
[[ -f "$ROOT/packaging/Distribution.xml.in" ]] || die "Missing Distribution template: $ROOT/packaging/Distribution.xml.in"
for component_plist in component-vst3.plist component-au.plist component-standalone.plist; do
    [[ -f "$ROOT/packaging/$component_plist" ]] || die "Missing component property list: $ROOT/packaging/$component_plist"
    /usr/bin/plutil -lint "$ROOT/packaging/$component_plist" >/dev/null \
        || die "packaging/$component_plist is not a valid property list."
done
[[ -s "$ROOT/LICENSE" ]] || die "Missing root LICENSE. Stemline's AGPLv3 licence must be bundled with every installer."
grep -q 'GNU AFFERO GENERAL PUBLIC LICENSE' "$ROOT/LICENSE" \
    || die "Root LICENSE does not contain the GNU Affero General Public License text; refusing to package."
[[ -s "$ROOT/NOTICE" ]] || die "Missing root NOTICE. Stemline's copyright and AGPLv3 statement must accompany every installer."
[[ -s "$ROOT/THIRD_PARTY_NOTICES.md" ]] || die "Missing root THIRD_PARTY_NOTICES.md; refusing to package without third-party attributions."

[[ -d "$BUILD_DIR" ]] || die "Build directory not found: $BUILD_DIR. Run scripts/build_plugin.sh first."
BUILD_DIR="$(cd "$BUILD_DIR" && pwd -P)"

AU_BUNDLE="$BUILD_DIR/Stemline_artefacts/Release/AU/Stemline.component"
VST3_BUNDLE="$BUILD_DIR/Stemline_artefacts/Release/VST3/Stemline.vst3"
STANDALONE_BUNDLE="$BUILD_DIR/StemlineDesktop_artefacts/Release/Stemline.app"
AU_BIN="$AU_BUNDLE/Contents/MacOS/Stemline"
VST3_BIN="$VST3_BUNDLE/Contents/MacOS/Stemline"
STANDALONE_BIN="$STANDALONE_BUNDLE/Contents/MacOS/Stemline"
[[ -d "$AU_BUNDLE" ]] || die "Missing AU bundle: $AU_BUNDLE. Run scripts/build_plugin.sh first."
[[ -d "$VST3_BUNDLE" ]] || die "Missing VST3 bundle: $VST3_BUNDLE. Run scripts/build_plugin.sh first."
[[ -d "$STANDALONE_BUNDLE" ]] || die "Missing standalone desktop app: $STANDALONE_BUNDLE. Run scripts/build_plugin.sh or scripts/build_desktop.sh first."
[[ -x "$AU_BIN" ]] || die "AU bundle has no executable at $AU_BIN."
[[ -x "$VST3_BIN" ]] || die "VST3 bundle has no executable at $VST3_BIN."
[[ -x "$STANDALONE_BIN" ]] || die "Standalone app has no executable at $STANDALONE_BIN."
[[ -f "$AU_BUNDLE/Contents/Info.plist" ]] || die "AU bundle has no Contents/Info.plist: $AU_BUNDLE"
[[ -f "$VST3_BUNDLE/Contents/Info.plist" ]] || die "VST3 bundle has no Contents/Info.plist: $VST3_BUNDLE"
[[ -f "$STANDALONE_BUNDLE/Contents/Info.plist" ]] || die "Standalone app has no Contents/Info.plist: $STANDALONE_BUNDLE"

RUNTIME_DIR="${RUNTIME_DIR:-$BUILD_DIR/StemlineNativeRuntime}"
[[ -d "$RUNTIME_DIR" ]] || die "Missing staged native runtime: $RUNTIME_DIR. Run scripts/build_native_mlx.sh then scripts/package_native_runtime.sh first."
RUNTIME_DIR="$(cd "$RUNTIME_DIR" && pwd -P)"

# Version: default from CMake, overridable, but it must match the built bundles.
if [[ ! -f "$ROOT/CMakeLists.txt" ]]; then
    die "Missing CMakeLists.txt; cannot determine the project version."
fi
CMAKE_VERSION="$(sed -nE 's/^[[:space:]]*project\(Stemline[[:space:]]+VERSION[[:space:]]+([^ )]+).*/\1/p' "$ROOT/CMakeLists.txt" | head -n 1)"
[[ -n "$CMAKE_VERSION" ]] || die "Could not read the project version from CMakeLists.txt."
if [[ -z "$VERSION" ]]; then
    VERSION="$CMAKE_VERSION"
fi
if [[ ! "$VERSION" =~ ^[0-9]+(\.[0-9]+){1,2}$ ]]; then
    die "Invalid version '$VERSION': use a numeric version such as 0.3.0 or 0.3 (no 'v' prefix or suffix)."
fi

plist_value() {
    /usr/libexec/PlistBuddy -c "Print :$2" "$1/Contents/Info.plist" 2>/dev/null || true
}
AU_VERSION="$(plist_value "$AU_BUNDLE" CFBundleShortVersionString)"
VST3_VERSION="$(plist_value "$VST3_BUNDLE" CFBundleShortVersionString)"
STANDALONE_VERSION="$(plist_value "$STANDALONE_BUNDLE" CFBundleShortVersionString)"
if [[ "$AU_VERSION" != "$VERSION" || "$VST3_VERSION" != "$VERSION" || "$STANDALONE_VERSION" != "$VERSION" ]]; then
    die "Version mismatch: package version is $VERSION but the built products report AU='${AU_VERSION:-missing}', VST3='${VST3_VERSION:-missing}' and Standalone='${STANDALONE_VERSION:-missing}'. Rebuild with scripts/build_plugin.sh, or pass the version the products were built with via --version."
fi

info "Packaging Stemline $VERSION (CMakeLists.txt reports $CMAKE_VERSION)"

# Native runtime contents.
for helper in "${HELPERS[@]}"; do
    [[ -x "$RUNTIME_DIR/bin/$helper" ]] \
        || die "Native runtime is missing executable bin/$helper under $RUNTIME_DIR. Run scripts/build_native_mlx.sh then scripts/package_native_runtime.sh."
done
for lib in libmlx.dylib libjaccl.dylib mlx.metallib; do
    [[ -f "$RUNTIME_DIR/lib/$lib" ]] || die "Native runtime is missing lib/$lib under $RUNTIME_DIR. Run scripts/build_native_mlx.sh then scripts/package_native_runtime.sh."
done
[[ -s "$RUNTIME_DIR/manifest.json" ]] || die "Native runtime is missing manifest.json under $RUNTIME_DIR. Run scripts/package_native_runtime.sh."
MANIFEST_NAME="$(/usr/bin/plutil -extract name raw -o - "$RUNTIME_DIR/manifest.json" 2>/dev/null || true)"
MANIFEST_PYTHON="$(/usr/bin/plutil -extract pythonRequired raw -o - "$RUNTIME_DIR/manifest.json" 2>/dev/null || true)"
[[ "$MANIFEST_NAME" == "Stemline Native MLX Runtime" ]] \
    || die "Unexpected manifest name '${MANIFEST_NAME:-}' in $RUNTIME_DIR/manifest.json (expected 'Stemline Native MLX Runtime')."
[[ "$MANIFEST_PYTHON" == "false" ]] \
    || die "manifest.json must declare pythonRequired=false; the packaged runtime is native-only. Re-run scripts/package_native_runtime.sh."

# Licences: the staged runtime must carry the current root licence and notices.
RUNTIME_LICENSES="$RUNTIME_DIR/licenses"
[[ -f "$RUNTIME_LICENSES/Stemline-AGPL-3.0.txt" ]] \
    || die "Native runtime is missing licenses/Stemline-AGPL-3.0.txt; rerun scripts/package_native_runtime.sh."
cmp -s "$ROOT/LICENSE" "$RUNTIME_LICENSES/Stemline-AGPL-3.0.txt" \
    || die "Staged runtime licence licenses/Stemline-AGPL-3.0.txt is stale versus root LICENSE; rerun scripts/package_native_runtime.sh."
[[ -f "$RUNTIME_LICENSES/Stemline-NOTICE.txt" ]] \
    || die "Native runtime is missing licenses/Stemline-NOTICE.txt; rerun scripts/package_native_runtime.sh."
cmp -s "$ROOT/NOTICE" "$RUNTIME_LICENSES/Stemline-NOTICE.txt" \
    || die "Staged runtime notice licenses/Stemline-NOTICE.txt is stale versus root NOTICE; rerun scripts/package_native_runtime.sh."
[[ -f "$RUNTIME_LICENSES/THIRD_PARTY_NOTICES.md" ]] \
    || die "Native runtime is missing licenses/THIRD_PARTY_NOTICES.md; rerun scripts/package_native_runtime.sh."
cmp -s "$ROOT/THIRD_PARTY_NOTICES.md" "$RUNTIME_LICENSES/THIRD_PARTY_NOTICES.md" \
    || die "Staged runtime THIRD_PARTY_NOTICES.md is stale versus root THIRD_PARTY_NOTICES.md; rerun scripts/package_native_runtime.sh."
for third_party in "$ROOT"/resources/licenses/*.txt; do
    [[ -f "$third_party" ]] || continue
    name="$(basename "$third_party")"
    [[ -f "$RUNTIME_LICENSES/$name" ]] \
        || die "Native runtime is missing third-party licence licenses/$name; rerun scripts/package_native_runtime.sh."
done

# Architecture: the installer is labelled arm64, so every executable payload
# must actually contain arm64 code.
check_arm64() {
    local label="$1" path="$2" archs
    archs="$(/usr/bin/lipo -archs "$path" 2>/dev/null || true)"
    [[ -n "$archs" ]] || die "$label is not a readable Mach-O binary: $path"
    case " $archs " in
        *" arm64 "*) ;;
        *) die "$label is not an arm64 binary (architectures: $archs): $path" ;;
    esac
}
check_arm64 "AU plug-in" "$AU_BIN"
check_arm64 "VST3 plug-in" "$VST3_BIN"
check_arm64 "Standalone desktop app" "$STANDALONE_BIN"
for helper in "${HELPERS[@]}"; do
    check_arm64 "native helper $helper" "$RUNTIME_DIR/bin/$helper"
done
check_arm64 "libmlx.dylib" "$RUNTIME_DIR/lib/libmlx.dylib"
check_arm64 "libjaccl.dylib" "$RUNTIME_DIR/lib/libjaccl.dylib"

# Minimum OS: the installer and README advertise macOS 15.0 or newer for this
# build. Refuse to publish a package whose binaries were built against a newer
# host OS unless they were explicitly targeted at 15.0.
check_macos_floor() {
    local label="$1" path="$2" minos major minor
    minos="$(/usr/bin/otool -l "$path" 2>/dev/null | /usr/bin/awk '/LC_BUILD_VERSION/{found=1; next} found && /minos/{print $2; exit}')"
    [[ "$minos" =~ ^[0-9]+(\.[0-9]+)*$ ]] \
        || die "Could not determine the minimum macOS version for $label: $path"
    IFS=. read -r major minor _ <<< "$minos"
    if (( major > 15 || (major == 15 && ${minor:-0} > 0) )); then
        die "$label requires macOS $minos, newer than this installer's declared minimum $MIN_MACOS. Rebuild targeting macOS $MIN_MACOS (MACOSX_DEPLOYMENT_TARGET=$MIN_MACOS and STEMLINE_EXTRA_CMAKE_ARGS=-DCMAKE_OSX_DEPLOYMENT_TARGET=$MIN_MACOS for build_plugin.sh, with the macOS 15 MLX wheel for build_native_mlx.sh). Do not relabel a host-only build."
    fi
}
check_macos_floor "AU plug-in" "$AU_BIN"
check_macos_floor "VST3 plug-in" "$VST3_BIN"
check_macos_floor "Standalone desktop app" "$STANDALONE_BIN"
for helper in "${HELPERS[@]}"; do
    check_macos_floor "native helper $helper" "$RUNTIME_DIR/bin/$helper"
done
check_macos_floor "libmlx.dylib" "$RUNTIME_DIR/lib/libmlx.dylib"
check_macos_floor "libjaccl.dylib" "$RUNTIME_DIR/lib/libjaccl.dylib"

# Output directory (created only after inputs validate).
mkdir -p "$DIST_DIR" || die "Could not create output directory: $DIST_DIR"
DIST_DIR="$(cd "$DIST_DIR" && pwd -P)"
OUT_PKG="$DIST_DIR/Stemline-${VERSION}-macOS-arm64.pkg"
OUT_SHA="$OUT_PKG.sha256"

# ---------------------------------------------------------------------------
# Stage payload under a private temporary directory
# ---------------------------------------------------------------------------
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/stemline-pkg.XXXXXX")" || die "Could not create a staging directory."
cleanup() {
    local status=$?
    trap - EXIT
    if [[ "$KEEP_STAGING" == "1" ]]; then
        printf 'Staging directory kept: %s\n' "$STAGE" >&2
    else
        rm -rf -- "$STAGE"
    fi
    exit "$status"
}
trap cleanup EXIT

STAGE_RUNTIME="$STAGE/root-runtime"
STAGE_VST3="$STAGE/root-vst3"
STAGE_AU="$STAGE/root-au"
STAGE_STANDALONE="$STAGE/root-standalone"
STAGE_PKGS="$STAGE/pkgs"
STAGE_RES="$STAGE/resources"
STAGE_SCRIPTS="$STAGE/scripts"
AU_REL="Library/Audio/Plug-Ins/Components/Stemline.component"
VST3_REL="Library/Audio/Plug-Ins/VST3/Stemline.vst3"
STANDALONE_REL="Applications/Stemline.app"
RUNTIME_REL="Library/Application Support/Stemline/runtime"

mkdir -p \
    "$STAGE_RUNTIME/$RUNTIME_REL/app/native" \
    "$STAGE_VST3/Library/Audio/Plug-Ins/VST3" \
    "$STAGE_AU/Library/Audio/Plug-Ins/Components" \
    "$STAGE_STANDALONE/Applications" \
    "$STAGE_PKGS" "$STAGE_RES" "$STAGE_SCRIPTS"

# ditto keeps bundle structure and symlinks intact; the flags strip resource
# forks, ACLs, quarantine flags and other xattrs so the payload stays clean.
DITTO_FLAGS=(--norsrc --noqtn --noacl --noextattr)
info "Staging AU, VST3, standalone app and native runtime"
/usr/bin/ditto "${DITTO_FLAGS[@]}" "$AU_BUNDLE" "$STAGE_AU/$AU_REL"
/usr/bin/ditto "${DITTO_FLAGS[@]}" "$VST3_BUNDLE" "$STAGE_VST3/$VST3_REL"
/usr/bin/ditto "${DITTO_FLAGS[@]}" "$STANDALONE_BUNDLE" "$STAGE_STANDALONE/$STANDALONE_REL"
/usr/bin/ditto "${DITTO_FLAGS[@]}" "$RUNTIME_DIR/bin" "$STAGE_RUNTIME/$RUNTIME_REL/app/native/bin"
/usr/bin/ditto "${DITTO_FLAGS[@]}" "$RUNTIME_DIR/lib" "$STAGE_RUNTIME/$RUNTIME_REL/app/native/lib"
/usr/bin/ditto "${DITTO_FLAGS[@]}" "$RUNTIME_LICENSES" "$STAGE_RUNTIME/$RUNTIME_REL/licenses"
/usr/bin/ditto "${DITTO_FLAGS[@]}" "$RUNTIME_DIR/manifest.json" "$STAGE_RUNTIME/$RUNTIME_REL/manifest.json"

# Normalise permissions in the copies only: directories traversable, files
# world-readable, existing executable bits preserved. pkgbuild archives them
# as root:wheel (--ownership recommended).
chmod -R u+rwX,go+rX "$STAGE_RUNTIME" "$STAGE_VST3" "$STAGE_AU" "$STAGE_STANDALONE"
/usr/bin/xattr -cr "$STAGE_RUNTIME" "$STAGE_VST3" "$STAGE_AU" "$STAGE_STANDALONE"

# Verify the signatures survived staging. build_plugin.sh always signs every
# bundle (ad-hoc by default), so a failure here means the build outputs are
# stale or damaged.
for staged in "$STAGE_AU/$AU_REL" "$STAGE_VST3/$VST3_REL" "$STAGE_STANDALONE/$STANDALONE_REL"; do
    if ! /usr/bin/codesign --verify --deep --strict "$staged"; then
        die "Code signature verification failed for ${staged##*/} after staging. Rebuild the bundle with scripts/build_plugin.sh."
    fi
done

# Guardrail: no model weights or model directories may enter the package.
MODEL_LEFTOVERS="$(/usr/bin/find "$STAGE_RUNTIME" "$STAGE_VST3" "$STAGE_AU" "$STAGE_STANDALONE" \( -type d -name models -o -type f \( \
    -iname '*.safetensors' -o -iname '*.ckpt' -o -iname '*.onnx' -o -iname '*.pt' \
    -o -iname '*.pth' -o -iname '*.th' -o -iname '*.gguf' -o -iname '*.ggml' \
    -o -iname '*.mlmodelc' -o -iname '*.mlpackage' \) \) -print)"
if [[ -n "$MODEL_LEFTOVERS" ]]; then
    printf '%s\n' "$MODEL_LEFTOVERS" >&2
    die "Refusing to package model weights or a models directory (see paths above)."
fi

# Installer UI resources. Only the staging copies get @VERSION@ substituted.
for resource in welcome.html readme.html conclusion.html; do
    src="$ROOT/packaging/resources/$resource"
    [[ -f "$src" ]] || die "Missing installer resource: $src"
    sed "s/@VERSION@/$VERSION/g" "$src" > "$STAGE_RES/$resource"
done
# The full AGPLv3 text is displayed before installation and also installed in
# runtime/licenses/Stemline-AGPL-3.0.txt (via the staged runtime).
cp "$ROOT/LICENSE" "$STAGE_RES/LICENSE.txt"

# Installer scripts. The runtime component is always installed and carries the
# postinstall that clears Gatekeeper quarantine flags from every installed
# component path; it never downloads or modifies unrelated files.
POSTINSTALL_SRC="$ROOT/packaging/scripts/postinstall"
[[ -f "$POSTINSTALL_SRC" ]] || die "Missing installer postinstall script: $POSTINSTALL_SRC"
cp "$POSTINSTALL_SRC" "$STAGE_SCRIPTS/postinstall"
chmod 755 "$STAGE_SCRIPTS/postinstall"

size_kb() {
    local kb
    kb="$(/usr/bin/du -sk "$1" | /usr/bin/awk '{print $1}')"
    [[ "$kb" =~ ^[0-9]+$ ]] || die "Could not compute payload size for $1 (got '$kb')."
    printf '%s' "$kb"
}
RUNTIME_KB="$(size_kb "$STAGE_RUNTIME")"
VST3_KB="$(size_kb "$STAGE_VST3")"
AU_KB="$(size_kb "$STAGE_AU")"
STANDALONE_KB="$(size_kb "$STAGE_STANDALONE")"
RUNTIME_PKG="Stemline-${VERSION}-runtime.pkg"
VST3_PKG="Stemline-${VERSION}-vst3.pkg"
AU_PKG="Stemline-${VERSION}-au.pkg"
STANDALONE_PKG="Stemline-${VERSION}-standalone.pkg"
sed -e "s/@VERSION@/$VERSION/g" \
    -e "s/@RUNTIME_ID@/$RUNTIME_ID/g" \
    -e "s/@VST3_ID@/$VST3_ID/g" \
    -e "s/@AU_ID@/$AU_ID/g" \
    -e "s/@STANDALONE_ID@/$STANDALONE_ID/g" \
    -e "s/@RUNTIME_PKG@/$RUNTIME_PKG/g" \
    -e "s/@VST3_PKG@/$VST3_PKG/g" \
    -e "s/@AU_PKG@/$AU_PKG/g" \
    -e "s/@STANDALONE_PKG@/$STANDALONE_PKG/g" \
    -e "s/@RUNTIME_KB@/$RUNTIME_KB/g" \
    -e "s/@VST3_KB@/$VST3_KB/g" \
    -e "s/@AU_KB@/$AU_KB/g" \
    -e "s/@STANDALONE_KB@/$STANDALONE_KB/g" \
    "$ROOT/packaging/Distribution.xml.in" > "$STAGE/Distribution.xml"
if [[ -x /usr/bin/xmllint ]]; then
    /usr/bin/xmllint --noout "$STAGE/Distribution.xml" || die "Generated Distribution.xml is not well-formed XML."
fi

# ---------------------------------------------------------------------------
# Build the component packages and the product archive
# ---------------------------------------------------------------------------
info "Building component packages (runtime ${RUNTIME_KB} KB, VST3 ${VST3_KB} KB, AU ${AU_KB} KB, standalone ${STANDALONE_KB} KB)"
/usr/bin/pkgbuild \
    --root "$STAGE_RUNTIME" \
    --scripts "$STAGE_SCRIPTS" \
    --identifier "$RUNTIME_ID" \
    --version "$VERSION" \
    --ownership recommended \
    --install-location "/" \
    "$STAGE_PKGS/$RUNTIME_PKG"

# Each bundle component uses its own component plist so it lands at the exact
# system-wide path on every build host, including macOS 15 runners.
/usr/bin/pkgbuild \
    --root "$STAGE_VST3" \
    --component-plist "$ROOT/packaging/component-vst3.plist" \
    --identifier "$VST3_ID" \
    --version "$VERSION" \
    --ownership recommended \
    --install-location "/" \
    "$STAGE_PKGS/$VST3_PKG"

/usr/bin/pkgbuild \
    --root "$STAGE_AU" \
    --component-plist "$ROOT/packaging/component-au.plist" \
    --identifier "$AU_ID" \
    --version "$VERSION" \
    --ownership recommended \
    --install-location "/" \
    "$STAGE_PKGS/$AU_PKG"

/usr/bin/pkgbuild \
    --root "$STAGE_STANDALONE" \
    --component-plist "$ROOT/packaging/component-standalone.plist" \
    --identifier "$STANDALONE_ID" \
    --version "$VERSION" \
    --ownership recommended \
    --install-location "/" \
    "$STAGE_PKGS/$STANDALONE_PKG"

PRODUCTBUILD_ARGS=(
    --distribution "$STAGE/Distribution.xml"
    --resources "$STAGE_RES"
    --package-path "$STAGE_PKGS"
    --identifier "$PRODUCT_ID"
    --version "$VERSION"
)
SIGNED_INSTALLER=0
if [[ "$SIGN_INSTALLER" == "1" && -n "$INSTALLER_IDENTITY" && "$INSTALLER_IDENTITY" != "-" ]]; then
    info "Signing installer with identity: $INSTALLER_IDENTITY"
    PRODUCTBUILD_ARGS+=(--sign "$INSTALLER_IDENTITY" --timestamp)
    SIGNED_INSTALLER=1
else
    info "Building unsigned installer package (no installer signing identity)"
fi

STAGED_PKG="$STAGE/Stemline-${VERSION}-macOS-arm64.pkg"
/usr/bin/productbuild "${PRODUCTBUILD_ARGS[@]}" "$STAGED_PKG"

# Sanity check every component payload before publishing the product archive
# to dist/. (pkgutil --payload-files on a multi-component product archive only
# reports one component, so list each built component package directly.)
: > "$STAGE/payload-files.txt"
for component_pkg in "$RUNTIME_PKG" "$VST3_PKG" "$AU_PKG" "$STANDALONE_PKG"; do
    /usr/sbin/pkgutil --payload-files "$STAGE_PKGS/$component_pkg" >> "$STAGE/payload-files.txt" \
        || die "pkgutil cannot read built component package: $component_pkg"
done
for expected in \
    "Stemline.component/Contents/MacOS/Stemline" \
    "Stemline.vst3/Contents/MacOS/Stemline" \
    "Stemline.app/Contents/MacOS/Stemline" \
    "Stemline.app/Contents/Resources/AppIcon.icns" \
    "runtime/app/native/bin/stemline-mlx-native" \
    "runtime/licenses/Stemline-AGPL-3.0.txt" \
    "runtime/licenses/Stemline-NOTICE.txt"; do
    grep -q "$expected" "$STAGE/payload-files.txt" \
        || die "Built package payload is missing expected path containing: $expected"
done
if grep -Eq 'models/|\.(safetensors|ckpt|onnx|pt|pth|th|gguf|ggml)$' "$STAGE/payload-files.txt"; then
    die "Built package payload unexpectedly contains model weights or a models directory."
fi

# The always-installed runtime component must carry the executable postinstall
# that clears Gatekeeper quarantine from every installed payload path. Expand
# the product archive without unpacking Payload to check the script, all four
# component packages and the optional component choices really made it into
# the .pkg.
VERIFY_EXPANDED="$STAGE/expanded-product"
/usr/sbin/pkgutil --expand "$STAGED_PKG" "$VERIFY_EXPANDED" \
    || die "Could not expand the built product archive for postinstall verification."
for component_pkg in "$RUNTIME_PKG" "$VST3_PKG" "$AU_PKG" "$STANDALONE_PKG"; do
    verify_name="${component_pkg%.pkg}.pkg"
    [[ -d "$VERIFY_EXPANDED/$verify_name" ]] \
        || die "Built product archive is missing component package: $verify_name"
done
VERIFY_DISTRIBUTION="$VERIFY_EXPANDED/Distribution"
[[ -f "$VERIFY_DISTRIBUTION" ]] \
    || die "Built product archive is missing its Distribution file."
for choice in vst3 au standalone; do
    grep -q "choice id=\"$choice\"" "$VERIFY_DISTRIBUTION" \
        || die "Built product archive is missing the $choice installer choice."
    grep -q "choice id=\"$choice\"[^>]*selected=\"true\"" "$VERIFY_DISTRIBUTION" \
        || die "Built product archive does not select $choice by default (or does not allow opting out)."
done
grep -q 'customize="always"' "$VERIFY_DISTRIBUTION" \
    || die "Built product archive does not present the optional-component choices."
VERIFY_POSTINSTALL="$(/usr/bin/find "$VERIFY_EXPANDED" -path '*/Scripts/postinstall' -type f -perm -111 -print -quit)"
[[ -n "$VERIFY_POSTINSTALL" ]] \
    || die "Built package is missing the executable postinstall script under the expanded product archive."
grep -q '/usr/bin/xattr -cr' "$VERIFY_POSTINSTALL" \
    || die "Built package postinstall does not clear quarantine attributes with xattr -cr."
for expected_path in "$AU_REL" "$VST3_REL" "$STANDALONE_REL" "$RUNTIME_REL"; do
    grep -Fq "$expected_path" "$VERIFY_POSTINSTALL" \
        || die "Built package postinstall does not cover $expected_path."
done

# Publish atomically into dist/ only after the complete package validated.
mv -f "$STAGED_PKG" "$OUT_PKG"
SHA_TMP="$STAGE/checksum.sha256"
( cd "$DIST_DIR" && /usr/bin/shasum -a 256 "$(basename "$OUT_PKG")" > "$SHA_TMP" )
mv -f "$SHA_TMP" "$OUT_SHA"

PKG_SIZE="$(/usr/bin/du -h "$OUT_PKG" | /usr/bin/awk '{print $1}')"
SHA256="$(/usr/bin/awk '{print $1}' "$OUT_SHA")"
echo
echo "Built installer:"
echo "  $OUT_PKG  ($PKG_SIZE)"
echo "  $OUT_SHA"
echo "  sha256: $SHA256"
echo
echo "Verify checksum:  (cd \"$DIST_DIR\" && shasum -a 256 -c \"$(basename "$OUT_SHA")\")"
echo "Inspect payload:  /usr/sbin/pkgutil --payload-files \"$OUT_PKG\""
echo "Installs:         /Library/Audio/Plug-Ins/Components/Stemline.component  (optional, selected by default)"
echo "                  /Library/Audio/Plug-Ins/VST3/Stemline.vst3  (optional, selected by default)"
echo "                  /Applications/Stemline.app  (optional, selected by default)"
echo "                  /Library/Application Support/Stemline/runtime/  (required)"
echo "No model weights are included."
if [[ "$SIGNED_INSTALLER" == "1" ]]; then
    echo "Installer signing: signed with '$INSTALLER_IDENTITY' (this script does not notarize)."
else
    echo "Installer signing: unsigned. Plug-in bundles keep the signatures from scripts/build_plugin.sh (ad-hoc by default). Not notarized."
fi
echo "Gatekeeper: user approves the package on their Mac; postinstall clears quarantine flags on the installed plug-ins and runtime."
