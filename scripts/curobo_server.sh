#!/usr/bin/env bash
# Manage the local GPU cuRobo IK + SAM 2.1 + YOLOE TCP service (127.0.0.1:5577).
# Usage: bash scripts/curobo_server.sh [start|stop|status] [extra args...]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

GPU_PYTHON="${CUROBO_PYTHON:-$REPO_DIR/.curobo_env/bin/python}"
LOG_DIR="$REPO_DIR/logs"
PIDF="$LOG_DIR/curobo_server.pid"
LOG="$LOG_DIR/curobo_server.log"
mkdir -p "$LOG_DIR"

running() {
  [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null
}

CMD="${1:-start}"
shift || true

case "$CMD" in
  stop)
    if running; then
      kill "$(cat "$PIDF")"
      echo "[curobo_server] stopped"
    else
      echo "[curobo_server] not running"
    fi
    rm -f "$PIDF"
    ;;
  status)
    if running; then
      echo "[curobo_server] running pid $(cat "$PIDF")"
    else
      echo "[curobo_server] not running"
    fi
    [ -f "$LOG" ] && grep -E "ready in" "$LOG" | tail -1 || true
    ;;
  start)
    if running; then
      echo "[curobo_server] already running pid $(cat "$PIDF")"
      exit 0
    fi
    if [ ! -x "$GPU_PYTHON" ]; then
      echo "[curobo_server] ERROR: GPU python not found at $GPU_PYTHON (set CUROBO_PYTHON=/path/to/python)"
      exit 1
    fi
    PYTHONPATH="$REPO_DIR" nohup "$GPU_PYTHON" -u -m ultra_lavira.services.curobo_server "$@" > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    for _ in $(seq 1 120); do
      if grep -qE "ready in" "$LOG" 2>/dev/null; then
        grep -E "ready in" "$LOG"
        exit 0
      fi
      if ! running; then
        echo "[curobo_server] server exited unexpectedly:"
        grep -vE "FutureWarning|^\s*$" "$LOG" | tail -15 || true
        exit 1
      fi
      sleep 2
    done
    echo "[curobo_server] not ready after 240 s"
    tail -5 "$LOG" || true
    exit 1
    ;;
  *)
    echo "Usage: $0 [start|stop|status] [extra curobo_server args...]"
    exit 2
    ;;
esac
