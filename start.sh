#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON="$ROOT/.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
  PYTHON="$(command -v python3 || command -v python)"
fi

if [ ! -d "$ROOT/frontend/node_modules" ]; then
  echo "Installing frontend dependencies..."
  (cd "$ROOT/frontend" && npm install)
fi

NODE="${NODE:-}"
if [ -z "$NODE" ]; then
  if command -v node >/dev/null 2>&1; then
    NODE="$(command -v node)"
  elif [ -x "/mnt/c/Program Files/nodejs/node.exe" ]; then
    NODE="/mnt/c/Program Files/nodejs/node.exe"
  fi
fi

PIDS=()
cleanup() {
  trap - INT TERM EXIT
  for pid in "${PIDS[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

echo "Starting backend on http://localhost:8000 ..."
"$PYTHON" -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 &
PIDS+=("$!")

echo "Starting frontend on http://localhost:5173 ..."
if [ -n "$NODE" ] && [ -f "$ROOT/frontend/node_modules/vite/bin/vite.js" ]; then
  (cd "$ROOT/frontend" && exec "$NODE" node_modules/vite/bin/vite.js) &
else
  (cd "$ROOT/frontend" && exec npm run dev) &
fi
PIDS+=("$!")

wait -n "${PIDS[@]}"
