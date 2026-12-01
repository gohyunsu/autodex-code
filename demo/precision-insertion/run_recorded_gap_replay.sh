#!/usr/bin/env bash
# Prepare and replay completed 1 mm upright positions with a 3 or 5 mm socket.
# No action starts camera or robot motion until explicitly requested.
set -Eeuo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 {3|5} {prepare|capture-reference|preflight|run|status}" >&2
  exit 2
fi
GAP=$1
ACTION=$2
if [[ $GAP != 3 && $GAP != 5 ]]; then
  echo "gap must be 3 or 5 mm" >&2
  exit 2
fi

ROOT=/home/hyunsu/precision-integrate-upright
PY=/home/hyunsu/.venvs/precision-vlm/bin/python
PROJECT=/home/hyunsu/precision_insertion_project
SHARED=$PROJECT/runtime/active_shared_data
PROFILE=$PROJECT/runtime/gap$GAP"_robotiq_rtx3090.env.sh"
CATALOG=$SHARED/AutoDex/precision_insertion/zerodex_capture4/recipient_gap$GAP"_endpoint_catalog_robotiq_2f85.json"
POSITION_CATALOG=$PROJECT/campaigns/replay_positions/gap1_upright_executed_positions.json
FIXED_SOURCE=$PROJECT/campaigns/zerodex_capture4_upright27_topdown000_gap1_20261201
RANDOM_SOURCE=$PROJECT/campaigns/zerodex_capture4_upright_random_topdown000_gap1_20261201
SOURCE_REFERENCE=$PROJECT/runs/zerodex_capture4/precision-insertion/robotiq_2f85/precision_key_cylinder_r15_h80/_pipeline_runs/upright_topdown_pad_live_20261201_2140
SOURCE_START=$SOURCE_REFERENCE/trial_preflights/0002/measured_start_state.json
SOURCE_REPORT=$SOURCE_REFERENCE/trial_preflights/0002/report.json
CAMPAIGN_ROOT=${CAMPAIGN_ROOT:-$PROJECT/campaigns/zerodex_capture4_upright_replay_gap$GAP"_20261201"}
REFERENCE=$CAMPAIGN_ROOT/reference_session
PREFLIGHT=$CAMPAIGN_ROOT/preflight
NOMINAL=$PROJECT/runtime/socket_targets/gap$GAP/proprio_nominal.json
RELOCATION_TARGET=$PROJECT/runtime/socket_targets/gap$GAP/proprio_relocation_target_compensated.json
ROBOT_CONFIG=$SHARED/AutoDex/precision_insertion/zerodex_capture4/franka_runtime.json
RELATION=$PROJECT/runtime/grasp_relations/robotiq_2f85/precision_key_cylinder_r15_h80/table_1_000_physical_20261201.npz

export PRECISION_ANALYTIC_GRASP_RELATION=$RELATION
export PRECISION_SAVED_GRASP_UPRIGHT_ADAPTATION=top_down_pad
export PRECISION_END_EFFECTOR=robotiq_2f85
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/autodex/planner/src:$ROOT:$ROOT/demo/precision-insertion:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

require_file() {
  if [[ ! -f $1 ]]; then
    echo "missing required file: $1" >&2
    exit 2
  fi
}

sync_positions() {
  "$PY" "$ROOT/demo/precision-insertion/prepare_gap_replay_campaign.py" \
    sync-positions \
    --fixed-campaign "$FIXED_SOURCE" \
    --random-root "$RANDOM_SOURCE" \
    --output "$POSITION_CATALOG"
}

case "$ACTION" in
  prepare)
    require_file "$PROFILE"
    require_file "$CATALOG"
    require_file "$NOMINAL"
    require_file "$RELOCATION_TARGET"
    sync_positions
    if [[ ! -f $CAMPAIGN_ROOT/campaign.json ]]; then
      "$PY" "$ROOT/demo/precision-insertion/prepare_gap_replay_campaign.py" \
        prepare --position-catalog "$POSITION_CATALOG" --gap-mm "$GAP" \
        --campaign-root "$CAMPAIGN_ROOT" --repeats 3 \
        --campaign-tag "gap$GAP"_upright_replay
    else
      echo "campaign already prepared: $CAMPAIGN_ROOT/campaign.json"
    fi
    ;;
  capture-reference)
    require_file "$PROFILE"
    require_file "$CATALOG"
    require_file "$CAMPAIGN_ROOT/campaign.json"
    if [[ -e $REFERENCE ]]; then
      echo "reference output already exists: $REFERENCE" >&2
      exit 2
    fi
    echo "Install the $GAP mm socket and turn on the workspace lights before capture."
    PRECISION_SYSTEM_PROFILE="$PROFILE" \
    PRECISION_ENDPOINT_CATALOG="$CATALOG" \
    bash "$ROOT/demo/precision-insertion/run_zerodex_capture4.sh" \
      --camera-only --output-dir "$REFERENCE" --socket-only
    ;;
  preflight)
    require_file "$PROFILE"
    require_file "$CATALOG"
    require_file "$CAMPAIGN_ROOT/campaign.json"
    require_file "$REFERENCE/ledger/frozen_session_calibration.json"
    require_file "$SOURCE_START"
    require_file "$SOURCE_REPORT"
    if [[ -e $PREFLIGHT ]]; then
      echo "preflight output already exists: $PREFLIGHT" >&2
      exit 2
    fi
    PRECISION_END_EFFECTOR=robotiq_2f85 \
    "$PY" "$ROOT/demo/precision-insertion/preflight_upright_campaign_grid.py" \
      --campaign "$CAMPAIGN_ROOT/campaign.json" \
      --shared-root "$SHARED" \
      --session "$REFERENCE/ledger/frozen_session_calibration.json" \
      --catalog "$CATALOG" \
      --measured-start-state "$SOURCE_START" \
      --source-preflight-report "$SOURCE_REPORT" \
      --fixed-candidate table/0/000 --gap-mm "$GAP" \
      --output-dir "$PREFLIGHT"
    ;;
  run)
    require_file "$PROFILE"
    require_file "$CATALOG"
    require_file "$CAMPAIGN_ROOT/campaign.json"
    require_file "$PREFLIGHT/report.json"
    require_file "$NOMINAL"
    require_file "$RELOCATION_TARGET"
    "$PY" -c 'import json,sys; p=json.load(open(sys.argv[1])); raise SystemExit(0 if p["all_positions_passed"] else 2)' "$PREFLIGHT/report.json"
    video_args=(--no-video-recording)
    if [[ ${PRECISION_REPLAY_RECORD_VIDEO:-0} == 1 ]]; then
      video_args=(--video-recording)
    fi
    "$PY" "$ROOT/demo/precision-insertion/run_81_trial_campaign.py" resume \
      --campaign-root "$CAMPAIGN_ROOT" \
      --system-profile "$PROFILE" \
      --endpoint-catalog "$CATALOG" \
      --no-archive-between-trials \
      "${video_args[@]}" \
      --socket-nominal-calibration "$NOMINAL" \
      --socket-relocation-target-calibration "$RELOCATION_TARGET" \
      --socket-relocation-threshold-mm 10 \
      --socket-relocation-robot-config "$ROBOT_CONFIG" \
      --socket-relocation-shared-root "$SHARED"
    ;;
  status)
    require_file "$CAMPAIGN_ROOT/campaign.json"
    "$PY" "$ROOT/demo/precision-insertion/run_81_trial_campaign.py" status \
      --campaign-root "$CAMPAIGN_ROOT"
    ;;
  *)
    echo "unknown action: $ACTION" >&2
    exit 2
    ;;
esac
