#!/usr/bin/env bash
# Run the gap-1 MV-GoTrack view-count ablation in a fixed order.
set -Eeuo pipefail

ACTION=${1:-status}
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
PY=${PRECISION_PLANNER_PY:-$HOME/.venvs/precision-vlm/bin/python}
PROJECT=$HOME/precision_insertion_project
SHARED=$PROJECT/runtime/active_shared_data
STAGE=$SHARED/AutoDex/precision_insertion/zerodex_capture4
SYSTEM_PROFILE=$SCRIPT_DIR/config/zerodex_capture4_franka_20261204.env.sh
CATALOG=$STAGE/recipient_gap1_endpoint_catalog_robotiq_2f85.json
RELOCATION=$PROJECT/calibration/robot_relocation/20261204_225313_franka_corrected
SOURCE_CAMPAIGN_ROOT=${PRECISION_MVGOTRACK_VIEW_SOURCE_CAMPAIGN_ROOT:-$PROJECT/campaigns/alignment_ablation_gap1_topdown_2x2_farther_20261211/nominal_direct}
SOURCE_CAMPAIGN=$SOURCE_CAMPAIGN_ROOT/campaign.json
POSITION_CATALOG=${PRECISION_MVGOTRACK_VIEW_POSITION_CATALOG:-$SOURCE_CAMPAIGN_ROOT/position_catalog_snapshot.json}
EXPERIMENT_ROOT=${PRECISION_MVGOTRACK_VIEW_EXPERIMENT_ROOT:-$PROJECT/campaigns/mvgotrack_view_ablation_gap1_topdown_2x2_farther_20261211}
RELATION=$PROJECT/runtime/grasp_relations/robotiq_2f85/precision_key_cylinder_r15_h80/table_1_000_physical_20261201.npz
LOCAL_ARCHIVE_ROOT=$PROJECT/postrun_archive_staging
CAPTURE_HOST=${PRECISION_CAPTURE4_SSH_HOST:-capture4@147.46.219.136}
CAPTURE_PORT=${PRECISION_CAPTURE4_SSH_PORT:-77}
CAPTURE_ROOT=${PRECISION_CAPTURE4_MVGOTRACK_ROOT:-/home/capture4/precision_insertion_mvgotrack}
WORKSTATION_ROOT=$PROJECT/runtime/mvgotrack_workstation
WORKSTATION_SOURCE=$WORKSTATION_ROOT/MV-GoTrack
WORKSTATION_CALIB=$HOME/shared_data/handeye_calibration_jisoo/20261204_225313_franka/0/cam_param

export PRECISION_GAP_MM=1
export PRECISION_ANALYTIC_GRASP_RELATION=$RELATION
export PRECISION_SAVED_GRASP_UPRIGHT_ADAPTATION=top_down_pad
export PRECISION_END_EFFECTOR=robotiq_2f85
export PRECISION_SOCKET_PERCEPTION_MODE=${PRECISION_SOCKET_PERCEPTION_MODE:-ignore_sil_loss}
# capture4 owns only read-only camera streaming. The healthy workstation RTX
# 3090 owns MV-GoTrack while capture4 awaits a driver reload/reboot.
export PRECISION_MVGOTRACK_ROOT=$WORKSTATION_ROOT
export PRECISION_MVGOTRACK_PYTHON=$PY
export PRECISION_MVGOTRACK_MANAGE_STREAM=0
export PRECISION_MVGOTRACK_ENDPOINT=tcp://127.0.0.1:5591
export PRECISION_MVGOTRACK_SSH_HOST=local
export PRECISION_MVGOTRACK_REMOTE_MANAGER=$WORKSTATION_ROOT/manage_mvgotrack.py
export PRECISION_MVGOTRACK_REMOTE_SESSION_ROOT=$WORKSTATION_ROOT/sessions
# The optimized background-prefetch path can remain paused after a live
# reinitialization on this workstation. Use the same persistent HTTP stream
# through the tracker's synchronous decoder for every view-count condition.
export PRECISION_MVGOTRACK_NO_PREFETCH=1
# Snapshot acquisition remains on capture4. SAM3/FoundPose command and PUB
# sockets terminate locally so capture4's shared GPU is not part of the run.
export PRECISION_INIT_DAEMON_IPS=${PRECISION_INIT_DAEMON_IPS:-127.0.0.1}
export PRECISION_REMOTE_CAMERA_ALLOW_PARTIAL=1
export PRECISION_ATTACH_CAMERAS=${PRECISION_ATTACH_CAMERAS:-1}
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/autodex/planner/src:$ROOT:$SCRIPT_DIR:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

require_file() {
  [[ -f $1 ]] || { echo "missing required file: $1" >&2; exit 2; }
}

prepare() {
  require_file "$POSITION_CATALOG"
  "$PY" "$SCRIPT_DIR/prepare_mvgotrack_view_ablation.py" \
    --root "$EXPERIMENT_ROOT" --position-catalog "$POSITION_CATALOG" \
    --source-campaign "$SOURCE_CAMPAIGN" >/dev/null
}

conditions() {
  printf '%s|%s\n' \
    two_view_25322642_26053248 25322642,26053248 \
    one_view_25322642 25322642 \
    four_view_capture4 26053248,25322639,25305462,25322642
}

common_args=(
  --system-profile "$SYSTEM_PROFILE"
  --endpoint-catalog "$CATALOG"
  --alignment-condition mvgotrack
  --video-recording
  --no-archive-between-trials
  --max-launch-retries 3
)

source_complete() {
  "$PY" - "$SOURCE_CAMPAIGN" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
slots = manifest.get("slots", ())
raise SystemExit(0 if len(slots) == 12 and all(
    row.get("status") == "completed" for row in slots) else 1)
PY
}

wait_for_source_campaign() {
  require_file "$SOURCE_CAMPAIGN"
  until source_complete; do
    echo "waiting for the 12-trial nominal-direct source campaign"
    sleep 15
  done
  while systemctl --user is-active --quiet \
      precision-nominal-direct-gap1-remaining.service; do
    sleep 5
  done
}

case "$ACTION" in
  deploy)
    mkdir -p "$WORKSTATION_ROOT/cam_param" "$WORKSTATION_ROOT/sessions"
    require_file "$WORKSTATION_SOURCE/deploy/live_tracker.py"
    require_file "$WORKSTATION_SOURCE/checkpoints/gotrack_checkpoint.pt"
    cp "$SCRIPT_DIR/capture4/manage_mvgotrack.py" "$WORKSTATION_ROOT/"
    cp "$WORKSTATION_CALIB/intrinsics.json" "$WORKSTATION_CALIB/extrinsics.json"       "$WORKSTATION_ROOT/cam_param/"
    printf '%s\n'       '{"capture4":{"ip":"127.0.0.1","cam_list":["26053248","25322639","25305462","25322642"]}}'       > "$WORKSTATION_ROOT/pc.json"
    if ! grep -q 'nargs="+"' "$WORKSTATION_SOURCE/deploy/live_tracker.py" ||       ! grep -q 'columns = min(2, len(panels))' "$WORKSTATION_SOURCE/deploy/run_4view.py" ||       ! grep -q 'cfg\["min_views"\] = 1' "$WORKSTATION_SOURCE/deploy/live_tracker.py"; then
      (cd "$WORKSTATION_SOURCE" && patch --forward --batch -p1         < "$SCRIPT_DIR/capture4/mvgotrack_variable_views.patch") || true
    fi
    grep -q 'nargs="+"' "$WORKSTATION_SOURCE/deploy/live_tracker.py"
    grep -q 'columns = min(2, len(panels))' "$WORKSTATION_SOURCE/deploy/run_4view.py"
    grep -q 'cfg\["min_views"\] = 1' "$WORKSTATION_SOURCE/deploy/live_tracker.py"
    chmod 755 "$WORKSTATION_ROOT/manage_mvgotrack.py"
    "$WORKSTATION_ROOT/manage_mvgotrack.py" stop || true

    ssh -p "$CAPTURE_PORT" "$CAPTURE_HOST"       "$CAPTURE_ROOT/manage_mvgotrack.py" stop || true
    scp -P "$CAPTURE_PORT"       "$SCRIPT_DIR/capture4/manage_mvgotrack.py"       "$SCRIPT_DIR/capture4/mvgotrack_stream.py"       "$SCRIPT_DIR/capture4/mvgotrack_variable_views.patch"       "$CAPTURE_HOST:$CAPTURE_ROOT/"
    ssh -p "$CAPTURE_PORT" "$CAPTURE_HOST"       "grep -q 'nargs=\"+\"' '$CAPTURE_ROOT/MV-GoTrack/deploy/live_tracker.py' ||        (cd '$CAPTURE_ROOT/MV-GoTrack' && patch -p1 < '$CAPTURE_ROOT/mvgotrack_variable_views.patch');        chmod 755 '$CAPTURE_ROOT/manage_mvgotrack.py' '$CAPTURE_ROOT/mvgotrack_stream.py';        '$CAPTURE_ROOT/manage_mvgotrack.py' start-stream;        '$CAPTURE_ROOT/manage_mvgotrack.py' status"
    mkdir -p "$HOME/.config/systemd/user"
    cp "$SCRIPT_DIR/systemd/precision-mvgotrack-camera-tunnel.service"       "$HOME/.config/systemd/user/"
    cp "$SCRIPT_DIR/systemd/precision-workstation-init-daemon.service"       "$HOME/.config/systemd/user/"
    cp "$SCRIPT_DIR/systemd/precision-mvgotrack-view-ablation.service"       "$HOME/.config/systemd/user/"
    systemctl --user daemon-reload
    systemctl --user enable --now precision-mvgotrack-camera-tunnel.service \
      precision-workstation-init-daemon.service
    ;;
  prepare)
    prepare
    ;;
  check)
    prepare
    require_file "$CATALOG"
    require_file "$RELATION"
    while IFS='|' read -r condition cameras; do
      echo "=== static check: $condition ($cameras) ==="
      PRECISION_MVGOTRACK_CAMERA_IDS=$cameras \
      PRECISION_SYSTEM_PROFILE=$SYSTEM_PROFILE \
      PRECISION_EXPERIMENT_PROFILE=mvgotrack_axis_alignment_capture4.env.sh \
      PRECISION_ENDPOINT_CATALOG=$CATALOG \
        bash "$SCRIPT_DIR/run_zerodex_capture4.sh" --check
    done < <(conditions)
    ;;
  run)
    prepare
    require_file "$CATALOG"
    require_file "$RELATION"
    while IFS='|' read -r condition cameras; do
      echo "=== run: $condition ($cameras) ==="
      export PRECISION_MVGOTRACK_CAMERA_IDS=$cameras
      "$PY" "$SCRIPT_DIR/run_81_trial_campaign.py" resume \
        --campaign-root "$EXPERIMENT_ROOT/$condition" \
        "${common_args[@]}"
    done < <(conditions)
    ;;
  unattended)
    wait_for_source_campaign
    "$0" deploy
    "$0" check
    "$0" run
    ;;
  status)
    prepare
    while IFS='|' read -r condition cameras; do
      echo "=== status: $condition ($cameras) ==="
      PRECISION_MVGOTRACK_CAMERA_IDS=$cameras \
      "$PY" "$SCRIPT_DIR/run_81_trial_campaign.py" status \
        --campaign-root "$EXPERIMENT_ROOT/$condition" \
        --alignment-condition mvgotrack
    done < <(conditions)
    ;;
  *)
    echo "usage: $0 {deploy|prepare|check|run|unattended|status}" >&2
    exit 2
    ;;
esac
