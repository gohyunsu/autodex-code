#!/usr/bin/env bash
# Resume exactly one unfinished alignment-ablation episode when the live
# Franka state stream and the already-owned capture4 stream are available.
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
PY=${PRECISION_PLANNER_PY:-$HOME/.venvs/precision-vlm/bin/python}
GAP_MM=${1:-1}
CONDITION=${2:-nominal_direct}
WAIT_SECONDS=${PRECISION_RESUME_WAIT_SECONDS:-5}
LOG_ROOT=${PRECISION_RESUME_LOG_ROOT:-$HOME/precision_insertion_project/runtime/logs}
STAMP=$(date +%Y%m%d_%H%M%S)
LOG=$LOG_ROOT/alignment_gap${GAP_MM}_${CONDITION}_resume_$STAMP.log
LOCK=${XDG_RUNTIME_DIR:-/tmp}/precision-alignment-episode-resume.lock

if [[ $GAP_MM != 1 && $GAP_MM != 3 && $GAP_MM != 5 ]]; then
  echo "gap must be 1, 3, or 5 mm" >&2
  exit 2
fi
if [[ $CONDITION != nominal_direct && $CONDITION != sam_half_ellipse ]]; then
  echo "condition must be nominal_direct or sam_half_ellipse" >&2
  exit 2
fi
if [[ ! $WAIT_SECONDS =~ ^[1-9][0-9]*$ ]]; then
  echo "PRECISION_RESUME_WAIT_SECONDS must be a positive integer" >&2
  exit 2
fi

mkdir -p "$LOG_ROOT"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "another alignment episode resume process is already running" >&2
  exit 3
fi

export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/autodex/planner/src:$ROOT:$SCRIPT_DIR:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

log() {
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$LOG"
}

franka_ready() {
  "$PY" - "$SCRIPT_DIR/probe_robot_feedback_only.py" <<'PY' >>"$LOG" 2>&1
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("feedback_probe", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
try:
    module.read_arm_feedback(host="127.0.0.1", timeout_s=2.0)
except Exception as exc:
    print(f"FR3 feedback unavailable: {type(exc).__name__}: {exc}")
    raise SystemExit(1)
PY
}

camera_ready() {
  "$PY" - <<'PY' >>"$LOG" 2>&1
from precision_insertion.camera_stream import attach_running_autodex_camera_stream

with attach_running_autodex_camera_stream(
        ("capture4",), ("147.46.219.136",), timeout_s=3.0):
    pass
PY
}

log "waiting for Franka feedback; no motion command has been sent"
while ! franka_ready; do
  # The daemon unit already owns its restart policy. `start` is a no-op while
  # it is active and does not interrupt a connection that just became live.
  systemctl --user start precision-zerodex-franka.service || true
  sleep "$WAIT_SECONDS"
done
log "Franka feedback ready"

log "waiting for the existing capture4 stream"
while ! camera_ready; do
  sleep "$WAIT_SECONDS"
done
log "capture4 stream ready; attaching without changing its owner"

# The campaign runner converts a stale `running` slot back to `pending`, skips
# completed slots, and commission mode returns after one newly completed slot.
# It performs its established key normalization, socket measurement, pick,
# transfer, insertion, extraction and reset sequence. No NAS path is used by
# this live invocation.
export PRECISION_ATTACH_CAMERAS=1
export PRECISION_ABLATION_RECORD_VIDEO=${PRECISION_ABLATION_RECORD_VIDEO:-0}
log "starting one unfinished episode: gap=$GAP_MM condition=$CONDITION"
set +e
bash "$SCRIPT_DIR/run_alignment_ablation_replay.sh" \
  "$GAP_MM" commission "$CONDITION" >>"$LOG" 2>&1
status=$?
set -e
log "campaign runner exited with status $status"
exit "$status"
