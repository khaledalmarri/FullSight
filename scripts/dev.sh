#!/usr/bin/env bash
# Run both halves of Full Sight: the Python backend and the Next.js frontend.
#
#   ./scripts/dev.sh              backend on :8000, frontend on :3000
#   BACKEND_PORT=8010 ./scripts/dev.sh
#
# They are separate services on purpose — Python owns speech recognition, the
# language model, retrieval and the database; Next.js owns the interface.
set -euo pipefail
cd "$(dirname "$0")/.."

BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-3000}"

if lsof -nP -iTCP:"$BACKEND_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $BACKEND_PORT is already in use. Set BACKEND_PORT to something else." >&2
  exit 1
fi

echo "→ backend  http://127.0.0.1:$BACKEND_PORT"
.venv/bin/python -m full_sight --port "$BACKEND_PORT" &
BACKEND_PID=$!

# The browser calls the API directly, so the frontend needs to know where it is.
echo "NEXT_PUBLIC_API_BASE=http://127.0.0.1:$BACKEND_PORT" > frontend/.env.local

echo "→ frontend http://localhost:$FRONTEND_PORT"
(cd frontend && npm run dev -- --port "$FRONTEND_PORT") &
FRONTEND_PID=$!

trap 'kill $BACKEND_PID $FRONTEND_PID 2>/dev/null || true' EXIT INT TERM
wait
