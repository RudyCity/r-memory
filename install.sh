#!/bin/sh
# r-memory installer (POSIX sh).
#
#   curl -fsSL https://raw.githubusercontent.com/RudyCity/r-memory/main/install.sh | sh
#
# Downloads the latest GitHub release tarball, verifies its SHA-256
# against the release SHA256SUMS.txt when present, installs production
# dependencies, and links r-memory / r-memory-mcp / r-memory-serve into
# $PREFIX/bin (default ~/.local/bin). Requires bun or node >= 18.
set -eu

REPO="${RMEM_REPO:-RudyCity/r-memory}"
PREFIX="${RMEM_INSTALL_PREFIX:-$HOME/.local}"
LIB="$PREFIX/lib/r-memory"

if command -v bun >/dev/null 2>&1; then
  RUNTIME=bun
elif command -v node >/dev/null 2>&1; then
  RUNTIME=node
else
  echo "r-memory: bun or node >= 18 is required" >&2
  exit 1
fi

api="https://api.github.com/repos/$REPO/releases/latest"
echo "r-memory: resolving latest release from $REPO ..."
TARBALL_URL="$(curl -fsSL "$api" | sed -n 's/.*"browser_download_url": *"\([^"]*\.tgz\)".*/\1/p' | head -n 1)"
if [ -z "$TARBALL_URL" ]; then
  echo "r-memory: no .tgz asset on the latest release" >&2
  exit 1
fi
ASSET="$(basename "$TARBALL_URL")"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "r-memory: downloading $ASSET ..."
curl -fsSL -o "$TMP/$ASSET" "$TARBALL_URL"

SUMS_URL="$(curl -fsSL "$api" | sed -n 's/.*"browser_download_url": *"\([^"]*SHA256SUMS\.txt\)".*/\1/p' | head -n 1)"
if [ -n "$SUMS_URL" ]; then
  echo "r-memory: verifying SHA-256 ..."
  curl -fsSL -o "$TMP/SHA256SUMS.txt" "$SUMS_URL"
  (cd "$TMP" && grep " $ASSET\$" SHA256SUMS.txt > asset.sums \
    && (sha256sum -c asset.sums 2>/dev/null || shasum -a 256 -c asset.sums))
fi

echo "r-memory: installing into $LIB ..."
rm -rf "$LIB"
mkdir -p "$LIB" "$PREFIX/bin"
tar -xzf "$TMP/$ASSET" -C "$LIB" --strip-components=1

echo "r-memory: installing production dependencies ..."
if [ "$RUNTIME" = bun ]; then
  (cd "$LIB" && bun install --production --ignore-scripts >/dev/null 2>&1 || npm install --omit=dev --ignore-scripts=false >/dev/null)
else
  (cd "$LIB" && npm install --omit=dev >/dev/null)
fi

for pair in "r-memory:cli.js" "r-memory-mcp:mcp.js" "r-memory-serve:server.js"; do
  name="${pair%%:*}"
  entry="${pair##*:}"
  cat > "$PREFIX/bin/$name" <<EOF
#!/bin/sh
exec $RUNTIME "$LIB/dist/$entry" "\$@"
EOF
  chmod +x "$PREFIX/bin/$name"
done

echo "r-memory: installed. Ensure $PREFIX/bin is on your PATH, then run:"
echo "  r-memory recall \"deploy window\""
