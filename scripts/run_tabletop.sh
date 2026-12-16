#!/usr/bin/env bash
# Ultra-LaViRA CLI launcher for Franka Panda (LA -> VA -> RA Geometry Contract).
#
# Examples:
#   bash scripts/run_tabletop.sh --shadow --no-robot --ik dls --npz sample.npz --mode auto --max-picks 2
#   bash scripts/run_tabletop.sh --real --cell config/franka_cell.json --mode auto --place 0.44,-0.45 --place-z 0.25 --video
#   bash scripts/run_tabletop.sh --real --cell config/franka_cell.json --mode auto --continuous --video
#   bash scripts/run_tabletop.sh --real --cell config/franka_cell.json --mode text --target "orange cup"
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
STOP_FILE="${FRANKA_STOP_FILE:-/tmp/franka_stop}"

NEED_CUROBO=1
IS_REAL=0
PREV=""
for arg in "$@"; do
  if [ "$arg" = "--real" ]; then
    IS_REAL=1
  fi
  if [ "$PREV" = "--ik" ] && [ "$arg" = "dls" ]; then
    NEED_CUROBO=0
  fi
  if [ "$arg" = "--ik=dls" ]; then
    NEED_CUROBO=0
  fi
  PREV="$arg"
done

if [ "$NEED_CUROBO" -eq 1 ]; then
  if ! python3 -c "import socket; s=socket.create_connection(('127.0.0.1', 5577), 2); s.close()" 2>/dev/null; then
    echo "[ultra_lavira] ERROR: curobo_server is not listening on 127.0.0.1:5577"
    echo "  Start it with: bash scripts/curobo_server.sh start"
    echo "  Or run offline CPU IK with: --ik dls"
    exit 1
  fi
fi

if [ "$IS_REAL" -eq 1 ]; then
  rm -f "$STOP_FILE"
fi

exec python3 -m ultra_lavira.run_tabletop "$@"
