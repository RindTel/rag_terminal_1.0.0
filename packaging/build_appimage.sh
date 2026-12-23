#!/usr/bin/env bash
# Build a QwenRAG AppImage from the PyInstaller onedir (dist/QwenRAG/).
#
#   bash packaging/build_appimage.sh [output.AppImage]
#
# Produces a single double-clickable file (users still `chmod +x` it once).
# Runs in CI on ubuntu-latest; not validated on the dev box (no appimagetool).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/QwenRAG-linux-x86_64.AppImage}"
APPDIR="$ROOT/AppDir"

[ -d "$ROOT/dist/QwenRAG" ] || { echo "dist/QwenRAG missing — run PyInstaller first"; exit 1; }

rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin"
cp -r "$ROOT/dist/QwenRAG/." "$APPDIR/usr/bin/"

# Launcher: resolve the AppImage's own dir and exec the bundled binary.
cat > "$APPDIR/AppRun" <<'EOF'
#!/bin/bash
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/bin/QwenRAG" "$@"
EOF
chmod +x "$APPDIR/AppRun"

cat > "$APPDIR/QwenRAG.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=QwenRAG
Comment=Local document chat — fully offline
Exec=QwenRAG
Icon=qwenrag
Categories=Office;Utility;
Terminal=false
EOF

# Placeholder icon (1x1 PNG). Replace packaging/qwenrag.png with a real icon later.
if [ -f "$ROOT/packaging/qwenrag.png" ]; then
  cp "$ROOT/packaging/qwenrag.png" "$APPDIR/qwenrag.png"
else
  python3 - "$APPDIR/qwenrag.png" <<'PY'
import sys, base64
open(sys.argv[1], "wb").write(base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="))
PY
fi

# Fixed versions with checksums: these run on the build machine and end up in the release.
fetch() {   # fetch <url> <sha256> <file>
  [ -f "$3" ] || curl -fsSL -o "$3" "$1"
  echo "$2  $3" | sha256sum -c --quiet - || { rm -f "$3"; echo "Bad checksum: $1"; exit 1; }
}
TOOLS="$ROOT/build/appimage-tools"
mkdir -p "$TOOLS"
fetch https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage \
  ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0 "$TOOLS/appimagetool"
fetch https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64 \
  2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d "$TOOLS/runtime"
chmod +x "$TOOLS/appimagetool"

# No FUSE needed with --appimage-extract-and-run.
ARCH=x86_64 "$TOOLS/appimagetool" --appimage-extract-and-run --runtime-file "$TOOLS/runtime" "$APPDIR" "$OUT"
rm -rf "$APPDIR"
echo "AppImage -> $OUT"
