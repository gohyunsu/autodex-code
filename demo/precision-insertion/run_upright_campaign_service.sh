#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/home/hyunsu/precision-integrate-upright
PY=/home/hyunsu/.venvs/precision-vlm/bin/python
FIXED=/home/hyunsu/precision_insertion_project/campaigns/zerodex_capture4_upright27_topdown000_gap1_20261201
RANDOM_ROOT=/home/hyunsu/precision_insertion_project/campaigns/zerodex_capture4_upright_random_topdown000_gap1_20261201
PROFILE=/home/hyunsu/precision_insertion_project/runtime/gap1_robotiq_rtx3090.env.sh
CATALOG=/home/hyunsu/precision_insertion_project/runs/zerodex_capture4/precision-insertion/robotiq_2f85/precision_key_cylinder_r15_h80/_pipeline_runs/upright_topdown_pad_live_20261201_2140/endpoint_catalog.json
SHARED=/home/hyunsu/precision_insertion_project/runtime/active_shared_data
REFERENCE=/home/hyunsu/precision_insertion_project/runs/zerodex_capture4/precision-insertion/robotiq_2f85/precision_key_cylinder_r15_h80/_pipeline_runs/upright_topdown_pad_live_20261201_2140
NOMINAL=/home/hyunsu/precision_insertion_project/runtime/socket_targets/gap1/proprio_nominal.json
RELOCATION_TARGET=/home/hyunsu/precision_insertion_project/runtime/socket_targets/gap1/proprio_relocation_target_compensated.json
ROBOT_CONFIG=/home/hyunsu/precision_insertion_project/runtime/active_shared_data/AutoDex/precision_insertion/zerodex_capture4/franka_runtime.json
RELATION=/home/hyunsu/precision_insertion_project/runtime/grasp_relations/robotiq_2f85/precision_key_cylinder_r15_h80/table_1_000_physical_20261201.npz
SKIP_FIXED_MARKER="$FIXED/SKIP_REMAINING_FIXED_POSITIONS"
POSITION_CATALOG=/home/hyunsu/precision_insertion_project/campaigns/replay_positions/gap1_upright_executed_positions.json

export PRECISION_ANALYTIC_GRASP_RELATION=$RELATION
export PRECISION_SAVED_GRASP_UPRIGHT_ADAPTATION=top_down_pad
export PRECISION_END_EFFECTOR=robotiq_2f85
export PYTHONUNBUFFERED=1
# The campaign runner directly invokes helper programs such as socket
# relocation in addition to launching the profiled pipeline wrapper. Bind
# those direct imports to this worktree as well; otherwise an older editable
# AutoDex checkout can win Python's import order and expose an incompatible
# planner constructor.
export PYTHONPATH="$ROOT/autodex/planner/src:$ROOT:$ROOT/demo/precision-insertion:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

common_socket_args=(
  --socket-nominal-calibration "$NOMINAL"
  --socket-relocation-target-calibration "$RELOCATION_TARGET"
  --socket-relocation-threshold-mm 10
  --socket-relocation-robot-config "$ROBOT_CONFIG"
  --socket-relocation-shared-root "$SHARED"
)

if [[ ! -e "$SKIP_FIXED_MARKER" ]]; then
  "$PY" "$ROOT/demo/precision-insertion/run_81_trial_campaign.py" resume \
    --campaign-root "$FIXED" \
    --system-profile "$PROFILE" \
    --endpoint-catalog "$CATALOG" \
    --no-archive-between-trials \
    "${common_socket_args[@]}"
else
  echo "[campaign] fixed grid skipped by $SKIP_FIXED_MARKER" >&2
fi

exec "$PY" "$ROOT/demo/precision-insertion/run_random_upright_continuation.py" \
  --root "$RANDOM_ROOT" \
  --system-profile "$PROFILE" \
  --endpoint-catalog "$CATALOG" \
  --shared-root "$SHARED" \
  --source-session "$REFERENCE/frozen_session_calibration.json" \
  --source-measured-start-state "$REFERENCE/trial_preflights/0002/measured_start_state.json" \
  --source-preflight-report "$REFERENCE/trial_preflights/0002/report.json" \
  --socket-nominal-calibration "$NOMINAL" \
  --socket-relocation-target-calibration "$RELOCATION_TARGET" \
  --socket-relocation-threshold-mm 10 \
  --socket-relocation-robot-config "$ROBOT_CONFIG" \
  --position-catalog "$POSITION_CATALOG" \
  --position-source-campaign "$FIXED"
