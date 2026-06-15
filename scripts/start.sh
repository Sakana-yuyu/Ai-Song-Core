#!/usr/bin/env bash
# start.sh — launch backend + frontend. Run scripts/bootstrap.sh first.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="$ROOT/.venv/bin/python"
BACKEND_DIR="$ROOT/backend"
FRONTEND_DIR="$ROOT/frontend"

if [ ! -x "$VENV_PY" ]; then
    echo ".venv not found. Run scripts/bootstrap.sh first." >&2
    exit 1
fi

cleanup() {
    [ -n "${FRONT_PID:-}" ] && kill "$FRONT_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "==> Starting backend (http://localhost:8000)"
(
    cd "$ROOT"
    "$VENV_PY" scripts/asc.py backend --host 127.0.0.1 --port 8000 --detach --wait-ready --startup-timeout 90
)

if [ -d "$FRONTEND_DIR/node_modules" ] && command -v npm >/dev/null 2>&1; then
    echo "==> Starting frontend (http://localhost:3000)"
    ( cd "$FRONTEND_DIR" && npm run dev ) &
    FRONT_PID=$!
else
    echo "frontend/node_modules missing or npm not installed — skipping frontend."
fi

if [ -n "${FRONT_PID:-}" ]; then
    wait "$FRONT_PID"
else
    echo "frontend 未启动，按 Ctrl+C 结束。"
    while true; do sleep 60; done
fi
