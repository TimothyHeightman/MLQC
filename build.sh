#!/usr/bin/env bash
# Build the site into dist/.
# Needs: rustup with the wasm32-unknown-unknown target (rustup target add wasm32-unknown-unknown),
# and wasm-bindgen-cli at the same version as the wasm-bindgen crate pinned in Cargo.lock.
set -euo pipefail
cd "$(dirname "$0")"

cargo build -p mlqc-app --release --target wasm32-unknown-unknown

want=$(cargo metadata --format-version 1 --locked |
  python3 -c 'import json, sys; print([p["version"] for p in json.load(sys.stdin)["packages"] if p["name"] == "wasm-bindgen"][0])')
have=$( (wasm-bindgen --version 2>/dev/null || true) | awk '{print $2}')
if [ "$have" != "$want" ]; then
  echo "wasm-bindgen-cli $want is needed (found: ${have:-none})."
  echo "Install it with:  cargo install wasm-bindgen-cli --version $want --locked"
  exit 1
fi

mkdir -p dist
wasm-bindgen --target web --no-typescript --out-dir dist --out-name mlqc_app \
  target/wasm32-unknown-unknown/release/mlqc_app.wasm
cp web/index.html web/style.css dist/
cp web/digits.html web/conv.html web/ising.html dist/
mkdir -p dist/fonts
cp web/fonts/* dist/fonts/
ls -l dist
