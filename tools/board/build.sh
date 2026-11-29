#!/usr/bin/env sh
# Rebuild src/srdiscovery/board/static/app.css after changing classes in the board's
# HTML/JS or input.css. Requires Node.js 18+.
set -e
cd "$(dirname "$0")"
npm ci --no-audit --no-fund 2>/dev/null || npm install --no-audit --no-fund
npm run build
