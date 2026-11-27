#!/bin/bash
# Builds the macOS installer (SchwanStems-<version>-macOS.pkg) from a finished Release build.
#
#   scripts/fetch-onnxruntime.sh
#   cmake -S . -B build -G Xcode && cmake --build build --config Release
#   scripts/make-pkg.sh build
#
# The installer puts the plugin in the system plugin folders:
#   /Library/Audio/Plug-Ins/VST3/        SchwanStems.vst3
#   /Library/Audio/Plug-Ins/Components/  SchwanStems.component
#
# Optional environment:
#   VERSION             version shown by the installer (default: the one in CMakeLists.txt)
#   CONFIG              build configuration to package (default: Release)
#   OUT_DIR             where the .pkg is written (default: dist/)
#   CODESIGN_IDENTITY   "Developer ID Application: ..." to sign the plugins (default: ad-hoc)
#   INSTALLER_IDENTITY  "Developer ID Installer: ..." to sign the installer (default: unsigned)
set -euo pipefail

if [[ "$(uname)" != "Darwin" ]]; then
    echo "make-pkg.sh has to run on macOS (it uses pkgbuild and productbuild)." >&2
    exit 1
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="$(cd "${1:-$ROOT/build}" && pwd)"
CONFIG="${CONFIG:-Release}"
OUT_DIR="${OUT_DIR:-$ROOT/dist}"
VERSION="${VERSION:-$(sed -nE 's/^project\(SchwanStems VERSION ([0-9.]+).*/\1/p' "$ROOT/CMakeLists.txt")}"
VERSION="${VERSION:-0.0.0}"
IDENTIFIER="com.ynfynytyng.schwanstems"
CODESIGN_IDENTITY="${CODESIGN_IDENTITY:--}"

VST3_BUNDLE="$BUILD_DIR/SchwanStems_artefacts/$CONFIG/VST3/SchwanStems.vst3"
AU_BUNDLE="$BUILD_DIR/SchwanStems_artefacts/$CONFIG/AU/SchwanStems.component"

for bundle in "$VST3_BUNDLE" "$AU_BUNDLE"; do
    if [[ ! -d "$bundle" ]]; then
        echo "Missing $bundle - build the $CONFIG configuration first." >&2
        exit 1
    fi
    if [[ ! -f "$bundle/Contents/Frameworks/libonnxruntime.dylib" ]]; then
        echo "Missing ONNX Runtime inside $bundle - the plugin would not load." >&2
        exit 1
    fi
    if [[ ! -x "$bundle/Contents/Helpers/schwanstems-cli" ]]; then
        echo "Missing the command-line tool inside $bundle." >&2
        exit 1
    fi
done

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
VST3_ROOT="$WORK/vst3-root/Library/Audio/Plug-Ins/VST3"
AU_ROOT="$WORK/au-root/Library/Audio/Plug-Ins/Components"
mkdir -p "$VST3_ROOT" "$AU_ROOT" "$WORK/packages" "$WORK/resources" "$WORK/au-scripts" "$OUT_DIR"

# Sign the library inside the bundle first, then the bundle around it.
sign_bundle() {
    if [[ "$CODESIGN_IDENTITY" == "-" ]]; then
        codesign --force --timestamp=none --sign - "$1/Contents/Frameworks/libonnxruntime.dylib"
        codesign --force --timestamp=none --sign - "$1/Contents/Helpers/schwanstems-cli"
        codesign --force --deep --timestamp=none --sign - "$1"
    else
        codesign --force --timestamp --options runtime --sign "$CODESIGN_IDENTITY" "$1/Contents/Frameworks/libonnxruntime.dylib"
        codesign --force --timestamp --options runtime --sign "$CODESIGN_IDENTITY" "$1/Contents/Helpers/schwanstems-cli"
        codesign --force --deep --timestamp --options runtime --sign "$CODESIGN_IDENTITY" "$1"
    fi
}

ditto "$VST3_BUNDLE" "$VST3_ROOT/SchwanStems.vst3"
sign_bundle "$VST3_ROOT/SchwanStems.vst3"
ditto "$AU_BUNDLE" "$AU_ROOT/SchwanStems.component"
sign_bundle "$AU_ROOT/SchwanStems.component"

# After installing an Audio Unit, restart the registrar so hosts see it without a reboot.
cat > "$WORK/au-scripts/postinstall" <<'POSTINSTALL'
#!/bin/bash
killall -9 AudioComponentRegistrar 2>/dev/null || true
exit 0
POSTINSTALL
chmod +x "$WORK/au-scripts/postinstall"

# build_component <name> <payload root> [scripts dir]
build_component() {
    local name="$1" root="$2" scripts="${3:-}"
    local plist="$WORK/$name.plist"

    # By default the installer "relocates" a bundle to wherever it finds another copy with the
    # same identifier (a build folder, for example) instead of the plugin folder. Turn that off.
    pkgbuild --analyze --root "$root" "$plist" >/dev/null
    local i=0
    while /usr/libexec/PlistBuddy -c "Set :$i:BundleIsRelocatable false" "$plist" >/dev/null 2>&1; do
        i=$((i + 1))
    done

    local args=(--root "$root" --component-plist "$plist" --identifier "$IDENTIFIER.$name"
                --version "$VERSION" --install-location /)
    if [[ -n "$scripts" ]]; then
        args+=(--scripts "$scripts")
    fi
    pkgbuild "${args[@]}" "$WORK/packages/$name.pkg"
}

build_component vst3 "$WORK/vst3-root"
build_component au "$WORK/au-root" "$WORK/au-scripts"

cat > "$WORK/resources/welcome.txt" <<WELCOME
SchwanStems $VERSION

Splits a song into stems (vocals, drums, bass, guitar, piano and everything else, plus synth and orchestral with two optional model files) and plays them back in time with your DAW, one stereo output per stem.

For Apple Silicon Macs running macOS 14 or later.

Choose VST3 (Ableton Live and most hosts), Audio Unit (Logic, GarageBand), or both on the next page. Rescan plugins in your DAW afterwards.

The first time you use it, the plugin offers to download its separation model (about 350 MB).
WELCOME

# BEGIN-DISTRIBUTION
cat > "$WORK/distribution.xml" <<DISTRIBUTION
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
    <title>SchwanStems $VERSION</title>
    <organization>com.ynfynytyng</organization>
    <domains enable_anywhere="false" enable_currentUserHome="false" enable_localSystem="true"/>
    <options customize="always" require-scripts="false" hostArchitectures="arm64"/>
    <volume-check>
        <allowed-os-versions>
            <os-version min="14.0"/>
        </allowed-os-versions>
    </volume-check>
    <welcome file="welcome.txt"/>
    <choices-outline>
        <line choice="vst3"/>
        <line choice="au"/>
    </choices-outline>
    <choice id="vst3" title="VST3" description="SchwanStems for Ableton Live and other VST3 hosts. Installed in /Library/Audio/Plug-Ins/VST3.">
        <pkg-ref id="$IDENTIFIER.vst3"/>
    </choice>
    <choice id="au" title="Audio Unit" description="SchwanStems for Logic Pro, GarageBand and other Audio Unit hosts. Installed in /Library/Audio/Plug-Ins/Components.">
        <pkg-ref id="$IDENTIFIER.au"/>
    </choice>
    <pkg-ref id="$IDENTIFIER.vst3" version="$VERSION" onConclusion="none">vst3.pkg</pkg-ref>
    <pkg-ref id="$IDENTIFIER.au" version="$VERSION" onConclusion="none">au.pkg</pkg-ref>
</installer-gui-script>
DISTRIBUTION
# END-DISTRIBUTION

OUTPUT="$OUT_DIR/SchwanStems-$VERSION-macOS.pkg"
product_args=(--distribution "$WORK/distribution.xml" --package-path "$WORK/packages" --resources "$WORK/resources")
if [[ -n "${INSTALLER_IDENTITY:-}" ]]; then
    product_args+=(--sign "$INSTALLER_IDENTITY" --timestamp)
fi
rm -f "$OUTPUT"
productbuild "${product_args[@]}" "$OUTPUT"

echo
echo "Built $OUTPUT"
installer -pkginfo -pkg "$OUTPUT" || true
if [[ -z "${INSTALLER_IDENTITY:-}" ]]; then
    echo "The installer is not signed. On another Mac, right-click it and choose Open the first time."
fi
