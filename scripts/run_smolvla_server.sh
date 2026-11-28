#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LEROBOT_DIR=${LEROBOT_DIR:-$(cd "$ROOT/../../lerobot" && pwd)}
WEIGHTS_DIR=""

if [[ ${1:-} == "--weights" ]]; then
  if [[ -z ${2:-} ]]; then
    echo "Usage: $0 [--weights /path/to/snapshot]" >&2
    exit 2
  fi
  WEIGHTS_DIR=$2
elif [[ $# -gt 0 ]]; then
  echo "Usage: $0 [--weights /path/to/snapshot]" >&2
  exit 2
fi

if [[ -z "$WEIGHTS_DIR" ]]; then
  export RC_ALLOW_BASE_MODEL_FALLBACK=1
else
  WEIGHTS_DIR=$(cd "$WEIGHTS_DIR" && pwd)
  export RC_WEIGHTS_DIR="$WEIGHTS_DIR"
  unset RC_ALLOW_BASE_MODEL_FALLBACK
fi

cd "$ROOT"
export PYTHONPATH="$ROOT/rc_sdk:$ROOT"
exec uv run --project "$LEROBOT_DIR" --extra smolvla python -m rc_sdk --manifest manifest.json
