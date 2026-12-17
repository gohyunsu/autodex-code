#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)

cd "$repo_root"
source demo/precision-insertion/config/zerodex_capture4_franka_20261204.env.sh
source demo/precision-insertion/config/zerodex_capture4.env.sh

# Keep the branch-local compatibility shim and cuRobo fork ahead of any
# AutoDex paths inherited by an interactive shell. This is the supported
# entry point for both plan-only and physical bread-transfer runs.
export PYTHONPATH="$PRECISION_EXTRA_PYTHONPATH:$PRECISION_CUROBO_PYTHONPATH:$repo_root/demo/bread-transfer:$repo_root/demo/precision-insertion:$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export PRECISION_ATTACH_CAMERAS=${PRECISION_ATTACH_CAMERAS:-0}

exec "$PRECISION_PLANNER_PY" demo/bread-transfer/run_bread_transfer.py "$@"
