#!/bin/bash
# Downloads the official ONNX Runtime build for this machine into third_party/onnxruntime/
# (include/ and lib/), which is where CMakeLists.txt looks for it.
#
#   scripts/fetch-onnxruntime.sh
#
# Optional environment:
#   ONNXRUNTIME_VERSION   release to fetch (default below)
set -euo pipefail

VERSION="${ONNXRUNTIME_VERSION:-1.31.1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/third_party/onnxruntime"

case "$(uname -s)-$(uname -m)" in
    Darwin-arm64)   CANDIDATES=("onnxruntime-osx-arm64-$VERSION" "onnxruntime-osx-universal2-$VERSION") ;;
    Darwin-x86_64)  CANDIDATES=("onnxruntime-osx-x86_64-$VERSION" "onnxruntime-osx-universal2-$VERSION") ;;
    Linux-x86_64)   CANDIDATES=("onnxruntime-linux-x64-$VERSION") ;;
    Linux-aarch64)  CANDIDATES=("onnxruntime-linux-aarch64-$VERSION") ;;
    *) echo "No ONNX Runtime download known for $(uname -s) $(uname -m)." >&2; exit 1 ;;
esac

if [[ -f "$DEST/VERSION_NUMBER" && "$(cat "$DEST/VERSION_NUMBER")" == "$VERSION" && -d "$DEST/lib" ]]; then
    echo "ONNX Runtime $VERSION is already in $DEST"
    exit 0
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

FOUND=""
for name in "${CANDIDATES[@]}"; do
    url="https://github.com/microsoft/onnxruntime/releases/download/v$VERSION/$name.tgz"
    echo "Trying $url"
    if curl -fsSL --retry 3 -o "$WORK/onnxruntime.tgz" "$url"; then
        FOUND="$name"
        break
    fi
done

if [[ -z "$FOUND" ]]; then
    echo "Could not download ONNX Runtime $VERSION. Set ONNXRUNTIME_VERSION to a release that exists." >&2
    exit 1
fi

rm -rf "$DEST"
mkdir -p "$DEST"
tar -xzf "$WORK/onnxruntime.tgz" -C "$DEST" --strip-components 1
find "$DEST" -name "*.dSYM" -prune -exec rm -rf {} +

if [[ "$(uname -s)" == "Darwin" ]]; then
    # Keep one plainly named library whose install name matches, so the plugin can carry it in
    # Contents/Frameworks and find it through @rpath.
    REAL="$(find "$DEST/lib" -type f -name "libonnxruntime*.dylib" | head -n 1)"
    if [[ -z "$REAL" ]]; then
        echo "The download did not contain libonnxruntime.dylib." >&2
        exit 1
    fi

    cp "$REAL" "$WORK/libonnxruntime.dylib"
    find "$DEST/lib" -name "libonnxruntime*.dylib" -delete
    cp "$WORK/libonnxruntime.dylib" "$DEST/lib/libonnxruntime.dylib"
    install_name_tool -id "@rpath/libonnxruntime.dylib" "$DEST/lib/libonnxruntime.dylib"
    codesign --force --sign - "$DEST/lib/libonnxruntime.dylib"
    lipo -archs "$DEST/lib/libonnxruntime.dylib"
fi

echo "$VERSION" > "$DEST/VERSION_NUMBER"
echo "ONNX Runtime $VERSION ($FOUND) is in $DEST"
