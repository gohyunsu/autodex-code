#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
PY=${PRECISION_PLANNER_PY:-$HOME/.venvs/precision-vlm/bin/python}

source "$SCRIPT_DIR/config/zerodex_capture4_franka_20261204.env.sh"
source "$SCRIPT_DIR/config/zerodex_capture4.env.sh"

export AUTODEX_STOCK_ROOT=$ROOT
export PRECISION_CAPTURE_ASSET_ROOT=$PRECISION_SHARED_ROOT
export PRECISION_MAIN_PROJECT_ROOT=$PRECISION_LOCAL_PROJECT_ROOT
export PRECISION_CAPTURE4_PROJECT_ROOT=$PRECISION_LOCAL_PROJECT_ROOT
export PRECISION_REMOTE_CAMERA_STREAM_URL=${PRECISION_REMOTE_CAMERA_STREAM_URL:-http://127.0.0.1:5484}
export PRECISION_REMOTE_CAMERA_IDS=${PRECISION_REMOTE_CAMERA_IDS:-$PRECISION_CAPTURE4_CAMERA_IDS}
FOUNDPOSE_ROOT=${PRECISION_FOUNDPOSE_ROOT:-$PRECISION_LOCAL_PROJECT_ROOT/runtime/mvgotrack_workstation/MV-GoTrack}
if [[ ! -f $FOUNDPOSE_ROOT/model/foundpose.py ]]; then
  echo "missing local FoundPose source: $FOUNDPOSE_ROOT" >&2
  exit 2
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$FOUNDPOSE_ROOT:$FOUNDPOSE_ROOT/external/bop_toolkit:$FOUNDPOSE_ROOT/external/dinov2:$ROOT/autodex/planner/src:$ROOT:$SCRIPT_DIR:$PRECISION_PARADEX_ROOT${PYTHONPATH:+:$PYTHONPATH}"

exec "$PY" "$SCRIPT_DIR/precision_init_daemon.py" \
  --port-mask 15006 --port-pose 15007 --port-cmd 16893
