#!/usr/bin/env bash
# Run the whole Harbour demo as one process: build the front end if it has not been built,
# then serve the app and the API together at http://127.0.0.1:8000/.
#
#   scripts/demo.sh
#
# Needs the Python environment in .venv (see requirements.txt) and Node.js with npm.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

if [ -x ".venv/Scripts/python.exe" ]; then
  python=".venv/Scripts/python.exe"
elif [ -x ".venv/bin/python" ]; then
  python=".venv/bin/python"
else
  python="${PYTHON:-python3}"
fi

if [ ! -f frontend/dist/index.html ]; then
  echo "frontend/dist is missing, so the front end is being built first."
  (cd frontend && { [ -d node_modules ] || npm ci; } && npm run build)
fi

if "$python" -c "import socket, sys; sys.exit(0 if socket.socket().connect_ex(('127.0.0.1', 8000)) == 0 else 1)"; then
  echo "Port 8000 is already in use. Stop the other process and run this again." >&2
  exit 1
fi

echo "Harbour is starting at http://127.0.0.1:8000/"
echo "The first portfolio request waits for the models to fit, about 15 seconds. Press Ctrl+C to stop."
exec "$python" -m robo.api
