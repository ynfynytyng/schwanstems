#!/bin/bash
# Puts ONNX Runtime for this machine into third_party/onnxruntime/ (include/ and lib/), which is
# where CMakeLists.txt looks for it.
#
#   scripts/fetch-onnxruntime.sh
#
# The files come from Microsoft's official NuGet package (Microsoft.ML.OnnxRuntime), which carries
# the C/C++ headers and the native library for every platform. ONNX Runtime's GitHub repository,
# and the release downloads that lived there, went offline in November 2026.
#
# Optional environment:
#   ONNXRUNTIME_VERSION   version to fetch (default below)
#   ONNXRUNTIME_SHA256    expected SHA-256 of the .nupkg, when fetching a version other than the default
set -euo pipefail

DEFAULT_VERSION="1.32.0"
DEFAULT_SHA256="a9150bc2992cbbb6722070da9910e1ffa989a8bfc67bdd5bb8e745ca755641db"   # of the 1.32.0 .nupkg on nuget.org

VERSION="${ONNXRUNTIME_VERSION:-$DEFAULT_VERSION}"
EXPECTED_SHA256="${ONNXRUNTIME_SHA256:-}"
if [[ -z "$EXPECTED_SHA256" && "$VERSION" == "$DEFAULT_VERSION" ]]; then
    EXPECTED_SHA256="$DEFAULT_SHA256"
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/third_party/onnxruntime"

case "$(uname -s)-$(uname -m)" in
    Darwin-arm64)   RUNTIME="osx-arm64" ;;
    Darwin-x86_64)  RUNTIME="osx-x64" ;;
    Linux-x86_64)   RUNTIME="linux-x64" ;;
    Linux-aarch64)  RUNTIME="linux-arm64" ;;
    *) echo "No ONNX Runtime build known for $(uname -s) $(uname -m)." >&2; exit 1 ;;
esac

if [[ -f "$DEST/VERSION_NUMBER" && "$(cat "$DEST/VERSION_NUMBER")" == "$VERSION" && -d "$DEST/lib" ]]; then
    echo "ONNX Runtime $VERSION is already in $DEST"
    exit 0
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

URL="https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$VERSION/microsoft.ml.onnxruntime.$VERSION.nupkg"
echo "Downloading $URL"
if ! curl -fsSL --retry 3 -o "$WORK/onnxruntime.nupkg" "$URL"; then
    echo "Could not download ONNX Runtime $VERSION from NuGet." >&2
    exit 1
fi

if command -v shasum >/dev/null 2>&1; then
    ACTUAL_SHA256="$(shasum -a 256 "$WORK/onnxruntime.nupkg" | cut -d' ' -f1)"
else
    ACTUAL_SHA256="$(sha256sum "$WORK/onnxruntime.nupkg" | cut -d' ' -f1)"
fi
echo "SHA-256: $ACTUAL_SHA256"

if [[ -n "$EXPECTED_SHA256" && "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]]; then
    echo "The package does not match the expected checksum ($EXPECTED_SHA256). Not using it." >&2
    exit 1
fi

mkdir -p "$WORK/package"
unzip -q "$WORK/onnxruntime.nupkg" -d "$WORK/package"

HEADER="$(find "$WORK/package" -name onnxruntime_cxx_api.h | head -n 1)"
LIBRARY_DIR="$WORK/package/runtimes/$RUNTIME/native"

if [[ -z "$HEADER" || ! -d "$LIBRARY_DIR" ]]; then
    echo "The package is not laid out as expected (headers or runtimes/$RUNTIME/native missing). It contains:" >&2
    (cd "$WORK/package" && find . -maxdepth 3 | sort | head -80) >&2
    exit 1
fi

rm -rf "$DEST"
mkdir -p "$DEST/include" "$DEST/lib"
cp -R "$(dirname "$HEADER")/." "$DEST/include/"

if [[ "$(uname -s)" == "Darwin" ]]; then
    # One plainly named library whose install name matches, so the plugin can carry it in
    # Contents/Frameworks and find it through @rpath.
    REAL="$(find "$LIBRARY_DIR" -maxdepth 1 -type f -name "libonnxruntime*.dylib" | head -n 1)"
    if [[ -z "$REAL" ]]; then
        echo "The package has no libonnxruntime.dylib for $RUNTIME." >&2
        ls -la "$LIBRARY_DIR" >&2
        exit 1
    fi

    cp "$REAL" "$DEST/lib/libonnxruntime.dylib"
    chmod u+w "$DEST/lib/libonnxruntime.dylib"
    # Renaming the library breaks Microsoft's signature, so replace it with a local (ad-hoc) one.
    codesign --remove-signature "$DEST/lib/libonnxruntime.dylib" 2>/dev/null || true
    install_name_tool -id "@rpath/libonnxruntime.dylib" "$DEST/lib/libonnxruntime.dylib"
    codesign --force --timestamp=none --sign - "$DEST/lib/libonnxruntime.dylib"
    echo "Architectures: $(lipo -archs "$DEST/lib/libonnxruntime.dylib" || true)"
    echo "Built for macOS: $(otool -l "$DEST/lib/libonnxruntime.dylib" | awk '/LC_BUILD_VERSION/ { found = 1 } found && /minos/ { print $2; exit }' || true)"
else
    cp "$LIBRARY_DIR"/libonnxruntime*.so* "$DEST/lib/"
    # The library asks to be found as libonnxruntime.so.1 at run time.
    if [[ -f "$DEST/lib/libonnxruntime.so" && ! -e "$DEST/lib/libonnxruntime.so.1" ]]; then
        ln -s libonnxruntime.so "$DEST/lib/libonnxruntime.so.1"
    fi
fi

echo "$VERSION" > "$DEST/VERSION_NUMBER"
echo "ONNX Runtime $VERSION ($RUNTIME) is in $DEST"
ls -lh "$DEST/lib"
