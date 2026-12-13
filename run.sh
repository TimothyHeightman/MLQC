#!/usr/bin/env bash
# Serve the playground on this machine and open it in the browser.
# Needs Python 3 and nothing else: the compiled site is in dist/.
#   ./run.sh          serves on port 8780
#   ./run.sh 9000     serves on another port
set -euo pipefail
cd "$(dirname "$0")"
PORT="${1:-8780}"
if [ ! -f dist/mlqc_app_bg.wasm ]; then
  echo "dist/ is not built yet. Run ./build.sh (needs Rust), or pull a release that includes dist/."
  exit 1
fi
URL="http://127.0.0.1:$PORT/"
echo "MLQC playground: $URL   (Ctrl-C to stop)"
( sleep 1; { command -v open >/dev/null && open "$URL"; } || { command -v xdg-open >/dev/null && xdg-open "$URL"; } || true ) &
# tools/serve.py is Python's file server plus one header, so that the browser never shows an old build.
exec python3 tools/serve.py "$PORT"
