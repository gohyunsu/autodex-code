#!/usr/bin/env bash
# Prepare/check/run the paired 12-trial pre-insertion alignment ablation.
set -Eeuo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "usage: $0 {1|3|5} {stage-local|prepare|check|commission|run|status} [nominal_direct|sam_half_ellipse|both]" >&2
  exit 2
fi
GAP=$1
ACTION=$2
CONDITION=${3:-both}
if [[ $GAP != 1 && $GAP != 3 && $GAP != 5 ]]; then
  echo "gap must be 1, 3, or 5 mm" >&2
  exit 2
fi
if [[ $CONDITION != nominal_direct &&
      $CONDITION != sam_half_ellipse && $CONDITION != both ]]; then
  echo "unknown alignment condition: $CONDITION" >&2
  exit 2
fi

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
PY=${PRECISION_PLANNER_PY:-$HOME/.venvs/precision-vlm/bin/python}
PROJECT=$HOME/precision_insertion_project
SHARED=$PROJECT/runtime/active_shared_data
STAGE=$SHARED/AutoDex/precision_insertion/zerodex_capture4
CATALOG=$STAGE/recipient_gap${GAP}_endpoint_catalog_robotiq_2f85.json
SYSTEM_PROFILE=$SCRIPT_DIR/config/zerodex_capture4_franka_20261204.env.sh
RELOCATION=$PROJECT/calibration/robot_relocation/20261204_225313_franka_corrected
PAIR_ROOT=${PRECISION_ABLATION_PAIR_ROOT:-$PROJECT/campaigns/alignment_ablation_gap${GAP}_franka_20261207_v2}
POSITION_CATALOG=${PRECISION_ABLATION_POSITION_CATALOG:-$RELOCATION/gap1_upright_executed_positions.json}
NOMINAL=${PRECISION_ABLATION_SOCKET_NOMINAL:-$RELOCATION/socket_targets/gap${GAP}/proprio_nominal.json}
RELOCATION_TARGET=${PRECISION_ABLATION_SOCKET_RELOCATION_TARGET:-$RELOCATION/socket_targets/gap${GAP}/proprio_relocation_target_compensated.json}
ROBOT_CONFIG=$STAGE/franka_runtime.json
RELATION=$PROJECT/runtime/grasp_relations/robotiq_2f85/precision_key_cylinder_r15_h80/table_1_000_physical_20261201.npz
LOCAL_ARCHIVE_ROOT=$PROJECT/postrun_archive_staging

export PRECISION_GAP_MM=$GAP
export PRECISION_ANALYTIC_GRASP_RELATION=$RELATION
export PRECISION_SAVED_GRASP_UPRIGHT_ADAPTATION=top_down_pad
export PRECISION_END_EFFECTOR=robotiq_2f85
# Estimate the socket as an unconstrained multi-view SE(3) pose. The support
# plane remains collision geometry; it does not replace the observed socket
# axis with the table normal.
export PRECISION_SOCKET_PERCEPTION_MODE=${PRECISION_SOCKET_PERCEPTION_MODE:-ignore_sil_loss}
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/autodex/planner/src:$ROOT:$SCRIPT_DIR:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

require_file() {
  if [[ ! -f $1 ]]; then
    echo "missing required file: $1" >&2
    exit 2
  fi
}

conditions() {
  if [[ $CONDITION == both ]]; then
    printf '%s\n' nominal_direct sam_half_ellipse
  else
    printf '%s\n' "$CONDITION"
  fi
}

prepare_assets() {
  if [[ ! -f $RELOCATION/relocation_report.json ]]; then
    "$PY" "$SCRIPT_DIR/prepare_alignment_ablation.py" relocate       --old-c2r "$HOME/calibration/zerodex_capture4/handeye/20261118_233621/solution/C2R.npy"       --new-c2r "$HOME/shared_data/handeye_calibration_jisoo/20261204_225313_franka/0/C2R.npy"       --old-calibration-dir "$HOME/calibration/zerodex_capture4/extrinsic/20261118_232125/solution_filtered"       --new-calibration-dir "$HOME/shared_data/handeye_calibration_jisoo/20261204_225313_franka/0/cam_param"       --source-table-plane "$PROJECT/calibration/table_plane/current/table_plane.json"       --source-position-catalog "$PROJECT/campaigns/replay_positions/gap1_upright_executed_positions.json"       --source-socket-targets-root "$PROJECT/runtime/socket_targets"       --output-root "$RELOCATION"
  fi
  if [[ ! -f $PAIR_ROOT/pair_manifest.json ]]; then
    "$PY" "$SCRIPT_DIR/prepare_alignment_ablation.py" prepare-pair       --pair-root "$PAIR_ROOT" --position-catalog "$POSITION_CATALOG"       --gap-mm "$GAP" --repeats 3 --grasp-relation "$RELATION"       --upright-adaptation top_down_pad
  fi
}

case "$ACTION" in
  stage-local)
    # This is the only action allowed to read NAS.  Live commission/run never
    # invokes the materializer and uses only the resulting local NVMe snapshot.
    PRECISION_NAS_PROJECT_ROOT=/mnt/paradex2/hyunsu/precision_insertion \
      "$PY" "$SCRIPT_DIR/materialize_zerodex_local_runtime.py" \
        --source-shared \
          /mnt/paradex2/hyunsu/precision_insertion/runtime/active_shared_data \
        --destination-shared "$SHARED" --gaps-mm 1,3,5
    ;;
  prepare)
    prepare_assets
    ;;
  check)
    prepare_assets
    require_file "$CATALOG"
    for condition in $(conditions); do
      if [[ $condition == nominal_direct ]]; then
        experiment=alignment_ablation_nominal_direct_capture4.env.sh
      else
        experiment=alignment_ablation_sam_half_ellipse_capture4.env.sh
      fi
      echo "=== static check: $condition ==="
      PRECISION_SYSTEM_PROFILE="$SYSTEM_PROFILE"       PRECISION_EXPERIMENT_PROFILE="$experiment"       PRECISION_ENDPOINT_CATALOG="$CATALOG"       bash "$SCRIPT_DIR/run_zerodex_capture4.sh" --check
    done
    ;;
  commission|run)
    prepare_assets
    require_file "$CATALOG"
    require_file "$NOMINAL"
    require_file "$RELOCATION_TARGET"
    require_file "$ROBOT_CONFIG"
    require_file "$RELATION"
    if [[ $ACTION == commission && $CONDITION == both ]]; then
      echo "commission requires one explicit condition" >&2
      exit 2
    fi
    video_args=(--no-video-recording)
    if [[ ${PRECISION_ABLATION_RECORD_VIDEO:-0} == 1 ]]; then
      video_args=(--video-recording)
    fi
    for condition in $(conditions); do
      extra=()
      if [[ $ACTION == commission ]]; then
        extra=(--stop-after-completed 1)
      fi
      "$PY" "$SCRIPT_DIR/run_81_trial_campaign.py" resume         --campaign-root "$PAIR_ROOT/$condition"         --system-profile "$SYSTEM_PROFILE"         --endpoint-catalog "$CATALOG"         --alignment-condition "$condition"         --no-archive-between-trials --nas-root "$LOCAL_ARCHIVE_ROOT" "${video_args[@]}" "${extra[@]}"         --socket-nominal-calibration "$NOMINAL"         --socket-relocation-target-calibration "$RELOCATION_TARGET"         --socket-relocation-threshold-mm 10         --socket-relocation-robot-config "$ROBOT_CONFIG"         --socket-relocation-shared-root "$SHARED"
    done
    ;;
  status)
    prepare_assets
    for condition in $(conditions); do
      echo "=== status: $condition ==="
      "$PY" "$SCRIPT_DIR/run_81_trial_campaign.py" status         --campaign-root "$PAIR_ROOT/$condition"         --alignment-condition "$condition"
    done
    ;;
  *)
    echo "unknown action: $ACTION" >&2
    exit 2
    ;;
esac
