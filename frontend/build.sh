#!/usr/bin/env bash
# Build the website CSS with the pinned Tailwind standalone CLI (no Node, no node_modules).
#   ./frontend/build.sh           one-off build (minified)
#   ./frontend/build.sh --watch   rebuild on change while editing
set -euo pipefail

TAILWIND_VERSION="v4.3.5"
# sha256 per platform, from the release's sha256sums.txt
SHA_macos_arm64="f3f4f5d1727e2b693b8f1c9a1492b5dd87008c86ea286bee1589cb458e6235fc"

here="$(cd "$(dirname "$0")" && pwd)"
bin="$here/.bin/tailwindcss"

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) platform="macos-arm64"; expected="$SHA_macos_arm64" ;;
  *) echo "No pinned checksum for $(uname -s)-$(uname -m); add it to build.sh from the release's sha256sums.txt." >&2; exit 1 ;;
esac

if [[ ! -x "$bin" ]]; then
  mkdir -p "$here/.bin"
  url="https://github.com/tailwindlabs/tailwindcss/releases/download/$TAILWIND_VERSION/tailwindcss-$platform"
  echo "Fetching Tailwind CLI $TAILWIND_VERSION ($platform)…"
  curl -fsSL "$url" -o "$bin.download"
  actual="$(shasum -a 256 "$bin.download" | cut -d' ' -f1)"
  if [[ "$actual" != "$expected" ]]; then
    rm -f "$bin.download"
    echo "Checksum mismatch for Tailwind CLI (got $actual)." >&2
    exit 1
  fi
  mv "$bin.download" "$bin"
  chmod +x "$bin"
fi

cd "$here/site"
if [[ "${1:-}" == "--watch" ]]; then
  exec "$bin" -i src/site.css -o assets/css/site.css --watch
fi
"$bin" -i src/site.css -o assets/css/site.css --minify
