#!/usr/bin/env bash
# Ultra-LaViRA launcher for Tianji Marvin Pro interactive bimanual manipulation.
#
# Examples:
#   # Offline shadow mode with Web HUD (zero hardware / zero GPU / zero API key required)
#   bash scripts/run_marvin.sh --shadow --port 8767
#
#   # Offline shadow mode connected to an OpenAI-compatible multimodal VLM
#   export LAVIRA_LLM_URL="https://api.openai.com/v1"
#   export LAVIRA_LLM_API_KEY="<your-api-key>"
#   export LAVIRA_LLM_MODEL="gpt-4o"
#   bash scripts/run_marvin.sh --shadow --port 8767
#
#   # Real Marvin Pro hardware (requires interactive terminal confirmation)
#   bash scripts/run_marvin.sh --real --cell config/marvin_cell.json --ik cpu --port 8767
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
STOP_FILE="${MARVIN_STOP_FILE:-/tmp/marvin_stop}"

# Load optional VLM environment file if configured
if [ -n "${LAVIRA_LLM_ENV_FILE:-}" ] && [ -f "$LAVIRA_LLM_ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  . "$LAVIRA_LLM_ENV_FILE"
  set +a
fi

IS_REAL=0
HAS_MODE=0
for arg in "$@"; do
  case "$arg" in
    --real)
      IS_REAL=1
      HAS_MODE=1
      ;;
    --shadow)
      HAS_MODE=1
      ;;
  esac
done

if [ "$IS_REAL" -eq 1 ] && [ -e "$STOP_FILE" ]; then
  echo "[ultra_lavira_marvin] ABORT: stop file exists at $STOP_FILE" >&2
  echo "  Clear it once the workspace is safe: rm -f \"$STOP_FILE\"" >&2
  exit 2
fi

if [ "$HAS_MODE" -eq 0 ]; then
  exec "$PYTHON_BIN" -u -m ultra_lavira_marvin.ui.server --shadow "$@"
fi

exec "$PYTHON_BIN" -u -m ultra_lavira_marvin.ui.server "$@"
