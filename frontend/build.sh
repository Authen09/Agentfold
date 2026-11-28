#!/usr/bin/env bash
# Build the website CSS with the pinned Tailwind standalone CLI (no Node, no node_modules).
#   ./frontend/build.sh           one-off build (minified)
#   ./frontend/build.sh --watch   rebuild on change while editing
set -euo pipefail

TAILWIND_VERSION="v4.3.5"
# sha256 per platform, copied from the release's sha256sums.txt
SHA_macos_arm64="f3f4f5d1727e2b693b8f1c9a1492b5dd87008c86ea286bee1589cb458e6235fc"
SHA_macos_x64="a63702686a3ed048b3135d84a73be49ea9d47f880c9b20e54b3ef60934ad8cdf"
SHA_linux_x64="e47695cee3f0d90623a91f3939b08bdee610eb5ad99340adff9d4145b284d6cc"
SHA_linux_arm64="ffcd0d21dbd7c605dc12743ff0c0b47debc963c86b399674084c1c8f2c96ecad"
SHA_linux_x64_musl="bb050edd13f15006d872a9bb1772b908618a8df6806d30bf095cba26a09e640b"
SHA_linux_arm64_musl="564dad3028c029b0c69042c66a7a79873ed7289b73fcb7b37973fbf79cb9a32f"

here="$(cd "$(dirname "$0")" && pwd)"
bin="$here/.bin/tailwindcss"

libc=""
if [[ "$(uname -s)" == "Linux" ]] && (ldd --version 2>&1 || true) | grep -qi musl; then
  libc="-musl"
fi

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64)          platform="macos-arm64" ;;
  Darwin-x86_64)         platform="macos-x64" ;;
  Linux-x86_64)          platform="linux-x64$libc" ;;
  Linux-aarch64|Linux-arm64) platform="linux-arm64$libc" ;;
  MINGW*|MSYS*|CYGWIN*)  echo "On Windows, run this script from WSL." >&2; exit 1 ;;
  *) echo "Tailwind publishes no binary for $(uname -s)-$(uname -m)." >&2; exit 1 ;;
esac
sha_var="SHA_${platform//-/_}"
expected="${!sha_var}"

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
