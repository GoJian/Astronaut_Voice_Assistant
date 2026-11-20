#!/usr/bin/env bash
# Build the web UI (needs Node.js; the Sparks don't have it) and optionally sync to a Spark.
#   scripts/build_web.sh                      build web/dist
#   scripts/build_web.sh jspark1.echo-tint.ts.net   build, then copy web/dist to ~/choana/web/dist there
set -euo pipefail
cd "$(dirname "$0")/../web"
[[ -d node_modules ]] || npm ci --no-fund --no-audit
npm run build
if [[ $# -ge 1 ]]; then
  rsync -az --delete dist/ "$1:choana/web/dist/"
  echo "synced web/dist to $1 (reload the page; no gateway restart needed)"
fi
