#!/usr/bin/env bash
# InsurAI local launcher for Linux and macOS.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# M0's PaddleOCR setup temporarily changes HOME; keep M5's Hugging Face cache
# anchored before the backend process starts.
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"

if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3.10, 3.11, or 3.12 is required (Python 3.13 is not currently supported)." >&2
    exit 1
fi

python3 scripts/sync_repository.py
python3 scripts/bootstrap.py
python3 scripts/bootstrap.py --ports-only

VENV_PYTHON="$PROJECT_DIR/backend/venv/bin/python"
BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
    trap - INT TERM EXIT
    [[ -z "$FRONTEND_PID" ]] || kill "$FRONTEND_PID" 2>/dev/null || true
    [[ -z "$BACKEND_PID" ]] || kill "$BACKEND_PID" 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

(
    cd "$PROJECT_DIR/backend"
    exec "$VENV_PYTHON" -m uvicorn app.main:app --port 8000 --host 127.0.0.1
) &
BACKEND_PID=$!

(
    cd "$PROJECT_DIR/frontend"
    exec npm run dev -- --host 127.0.0.1 --port 5173
) &
FRONTEND_PID=$!

echo "InsurAI frontend: http://127.0.0.1:5173"
echo "InsurAI backend:  http://127.0.0.1:8000"
echo "API docs:         http://127.0.0.1:8000/api/docs"
echo "Press Ctrl+C to stop both services."
wait
