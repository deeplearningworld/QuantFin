#!/usr/bin/env bash
set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
BACKEND_PORT="${BACKEND_PORT:-8765}"

echo "=== Installing backend deps ==="
cd "$ROOT/backend"
pip install -r requirements.txt -q

echo "=== Installing frontend deps ==="
cd "$ROOT/frontend"
npm install --legacy-peer-deps -q --cache /tmp/npm-cache

# Write frontend env if not present
if [ ! -f "$ROOT/frontend/.env.local" ]; then
  echo "NEXT_PUBLIC_WS_URL=ws://localhost:${BACKEND_PORT}" > "$ROOT/frontend/.env.local"
fi

echo ""
echo "Starting backend on :${BACKEND_PORT} ..."
cd "$ROOT/backend"
BACKEND_PORT="$BACKEND_PORT" python main.py > /tmp/hft-backend.log 2>&1 &
BACKEND_PID=$!

echo "Starting frontend on :3000 ..."
cd "$ROOT/frontend"
npm run dev > /tmp/hft-frontend.log 2>&1 &
FRONTEND_PID=$!

echo ""
echo "  Backend  → http://localhost:${BACKEND_PORT}"
echo "  Frontend → http://localhost:3000"
echo "  Logs     → /tmp/hft-backend.log  /tmp/hft-frontend.log"
echo ""
echo "Press Ctrl+C to stop both."

trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit 0" INT TERM
wait
