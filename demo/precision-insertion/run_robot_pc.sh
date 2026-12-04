#!/usr/bin/env bash
# Run the board-9 cylinder pipeline for an explicit radial-gap size. Manage daemons separately with
# manage_robot_pc_services.sh; this script never starts or stops a service.
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${PRECISION_REPO_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}
STAGE=${PRECISION_STAGE_ROOT:-}
PY=${PRECISION_PLANNER_PY:-python3}
CHECK_PY=${PRECISION_CHECK_PY:-python3}
MODE=${1:---run}
GAP_MM=${PRECISION_GAP_MM:-20}
SCENE_MODE=${PRECISION_SCENE_MODE:-board_free}
TABLE_SURFACE_Z_M=${PRECISION_TABLE_SURFACE_Z_M:-}
TABLE_PLANE_CONFIG=${PRECISION_TABLE_PLANE_CONFIG:-}
CAMERA_IDS=${PRECISION_CAPTURE4_CAMERA_IDS:-}
BOARD_FIT_CAMERA_IDS=${PRECISION_BOARD_FIT_CAMERA_IDS:-}
CALIB_DIR=${PRECISION_CALIB_DIR:-}
C2R_NPY=${PRECISION_C2R_NPY:-}

source "$SCRIPT_DIR/config/nas_namespace.sh"

case "$GAP_MM" in
  1|3|5|10|15|20) ;;
  *) echo "PRECISION_GAP_MM must be one of 1, 3, 5, 10, 15, 20" >&2; exit 2 ;;
esac

if [[ "$MODE" != --run && "$MODE" != --check && "$MODE" != --plan-only ]]; then
  echo "usage: $0 [--run|--check|--plan-only]" >&2
  exit 2
fi
if [[ "$SCENE_MODE" != charuco_board && "$SCENE_MODE" != board_free ]]; then
  echo "PRECISION_SCENE_MODE must be charuco_board or board_free" >&2; exit 2
fi
if [[ -z "$STAGE" ]]; then
  echo "PRECISION_STAGE_ROOT must name the active cylindrical recipient stage" >&2
  exit 2
fi
precision_require_allowed_nas_path PRECISION_STAGE_ROOT "$STAGE"
if [[ ! -d "$STAGE" ]]; then
  echo "active cylindrical recipient stage is missing: $STAGE" >&2
  exit 2
fi
STAGE=$(realpath -e "$STAGE")
if [[ "$SCENE_MODE" == board_free && -z "$TABLE_SURFACE_Z_M" ]]; then
  TABLE_PLANE_CONFIG=${TABLE_PLANE_CONFIG:-$STAGE/table_plane.json}
  if [[ ! -f "$TABLE_PLANE_CONFIG" ]]; then
    echo "board_free needs PRECISION_TABLE_PLANE_CONFIG or explicit PRECISION_TABLE_SURFACE_Z_M" >&2
    exit 2
  fi
  TABLE_SURFACE_Z_M=$(
    "$CHECK_PY" - "$TABLE_PLANE_CONFIG" "$SCRIPT_DIR" <<'PY'
import sys
sys.path.insert(0, sys.argv[2])
from precision_insertion.table_surface import load_table_surface_z
print(load_table_surface_z(sys.argv[1]))
PY
  )
fi

cd "$ROOT"
export PYTHONPATH="${PRECISION_CUROBO_PYTHONPATH:+$PRECISION_CUROBO_PYTHONPATH:}${PRECISION_PARADEX_ROOT:+$PRECISION_PARADEX_ROOT:}${PRECISION_EXTRA_PYTHONPATH:+$PRECISION_EXTRA_PYTHONPATH:}$ROOT:$ROOT/demo/precision-insertion:$ROOT/src"
export PRECISION_TIMING_LOCAL_ROOT=${PRECISION_TIMING_LOCAL_ROOT:-/tmp/precision-insertion-timing}
export PRECISION_FR3_INSPIRE_URDF=${PRECISION_FR3_INSPIRE_URDF:-$ROOT/autodex/planner/src/curobo/content/assets/robot/fr3_inspire_description/fr3_inspire_oct12_mount.urdf}
export PRECISION_FR3_GRIPPER_URDF=${PRECISION_FR3_GRIPPER_URDF:-$ROOT/autodex/planner/src/curobo/content/assets/robot/fr3_gripper_description/fr3_gripper.urdf}
export PRECISION_FR3_ROBOTIQ_URDF=${PRECISION_FR3_ROBOTIQ_URDF:-$ROOT/autodex/planner/src/curobo/content/assets/robot/fr3_robotiq_2f85_description/fr3_robotiq_2f85.urdf}
export PRECISION_XARM_ROBOTIQ_URDF=${PRECISION_XARM_ROBOTIQ_URDF:-$ROOT/autodex/planner/src/curobo/content/assets/robot/xarm_robotiq_2f85_description/xarm_robotiq_2f85.urdf}
ROBOT_ARM=${PRECISION_ROBOT_ARM:-franka}
case "$ROBOT_ARM" in
  franka|xarm) ;;
  *) echo "PRECISION_ROBOT_ARM must be franka or xarm" >&2; exit 2 ;;
esac
END_EFFECTOR=${PRECISION_END_EFFECTOR:-inspire}
case "$END_EFFECTOR" in
  inspire|franka_gripper|robotiq_2f85) ;;
  *) echo "PRECISION_END_EFFECTOR must be inspire, franka_gripper, or robotiq_2f85" >&2; exit 2 ;;
esac
if [[ "$ROBOT_ARM" == xarm && "$END_EFFECTOR" != robotiq_2f85 ]]; then
  echo "xArm precision mode requires PRECISION_END_EFFECTOR=robotiq_2f85" >&2
  exit 2
fi
export PRECISION_VLM_CAMERA_IDS=${PRECISION_VLM_CAMERA_IDS:-24122734,25305463,25322638,25322649,25305461}
PRECISION_XY_ESTIMATOR=${PRECISION_XY_ESTIMATOR:-vlm}
XY_UPDATE_WEIGHT=${PRECISION_XY_UPDATE_WEIGHT:-1.0}
LABEL_MODE=${PRECISION_LABEL_MODE:-vlm_only}
# PRECISION_SKIP_LABELING is an execution mode, not merely a VLM-loading
# optimization.  The ZeroDex profile defaults to interactive manual labels,
# so force a non-interactive label mode here as well as selecting the
# MotionOnlyNoLabelBackend in franka_integration.py.  Otherwise the lift
# checkpoint still calls input() even though inference was explicitly skipped.
if [[ ${PRECISION_SKIP_LABELING:-0} == 1 ]]; then
  LABEL_MODE=vlm_only
fi

LAUNCH_TEMPLATE=${PRECISION_LAUNCH_TEMPLATE:-$STAGE/launch.json}
if [[ "$END_EFFECTOR" == franka_gripper ]]; then
  DEFAULT_CATALOG="$STAGE/recipient_gap${GAP_MM}_endpoint_catalog_franka_gripper.json"
elif [[ "$END_EFFECTOR" == robotiq_2f85 ]]; then
  DEFAULT_CATALOG="$STAGE/recipient_gap${GAP_MM}_endpoint_catalog_robotiq_2f85.json"
else
  DEFAULT_CATALOG="$STAGE/recipient_gap${GAP_MM}_endpoint_catalog.json"
fi
CATALOG=${PRECISION_ENDPOINT_CATALOG:-$DEFAULT_CATALOG}
ROBOT=${PRECISION_ROBOT_CONFIG:-$STAGE/franka_runtime.json}
RUN_OUTPUT_ROOT=${PRECISION_RUN_OUTPUT_ROOT:-}
precision_require_allowed_nas_path PRECISION_LAUNCH_TEMPLATE "$LAUNCH_TEMPLATE"
precision_require_allowed_nas_path PRECISION_ENDPOINT_CATALOG "$CATALOG"
precision_require_allowed_nas_path PRECISION_ROBOT_CONFIG "$ROBOT"
precision_require_allowed_nas_path PRECISION_RUN_OUTPUT_ROOT "$RUN_OUTPUT_ROOT"
precision_require_allowed_nas_path PRECISION_REUSE_SESSION_EVIDENCE \
  "${PRECISION_REUSE_SESSION_EVIDENCE:-}"
precision_require_allowed_nas_path PRECISION_CALIB_DIR "$CALIB_DIR"
precision_require_allowed_nas_path PRECISION_C2R_NPY "$C2R_NPY"
precision_require_allowed_nas_path PRECISION_TABLE_PLANE_CONFIG \
  "$TABLE_PLANE_CONFIG"
if [[ ${PRECISION_REQUIRE_LOCAL_RUNTIME_INPUTS:-0} == 1 ]]; then
  for precision_input in \
    "$STAGE" "$LAUNCH_TEMPLATE" "$CATALOG" "$ROBOT" \
    "${PRECISION_REUSE_SESSION_EVIDENCE:-}" "$CALIB_DIR" "$C2R_NPY" \
    "$TABLE_PLANE_CONFIG"; do
    precision_require_local_runtime_path runtime_input "$precision_input"
  done
  unset precision_input
fi
if [[ ${PRECISION_REQUIRE_LOCAL_RUNTIME_WRITES:-0} == 1 ]]; then
  for precision_output in \
    "$RUN_OUTPUT_ROOT" "${PRECISION_RECORDING_RECEIPT_ROOT:-}" \
    "${PRECISION_TIMING_LOCAL_ROOT:-}" \
    "${PRECISION_RECORDING_TRIGGER_ROOT:-}"; do
    precision_require_local_runtime_path runtime_output "$precision_output"
  done
  unset precision_output
fi
for required in "$LAUNCH_TEMPLATE" "$CATALOG" "$ROBOT"; do
  if [[ ! -f "$required" ]]; then
    echo "active recipient-stage input is missing: $required" >&2
    exit 2
  fi
done

if [[ "$MODE" == --check ]]; then
  CHECK_LAUNCH=$(mktemp /tmp/precision-launch-check.XXXXXX.json)
  trap 'rm -f "$CHECK_LAUNCH"' EXIT
  "$CHECK_PY" - "$LAUNCH_TEMPLATE" "$CHECK_LAUNCH" "$GAP_MM" "$SCENE_MODE" \
    "$TABLE_SURFACE_Z_M" "$TABLE_PLANE_CONFIG" "$CAMERA_IDS" "$BOARD_FIT_CAMERA_IDS" \
    "$CALIB_DIR" "$C2R_NPY" <<'PY'
import json
import os
from pathlib import Path
import sys

record = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
record["mode"] = {"family": "cylinder", "gap_mm": int(sys.argv[3])}
scene_mode, table_z, table_config = sys.argv[4:7]
camera_ids, board_fit_camera_ids, calib_dir, c2r_npy = sys.argv[7:11]
if camera_ids:
    record["camera_ids"] = [value.strip() for value in camera_ids.split(",")
                            if value.strip()]
if board_fit_camera_ids:
    record["board_fit_camera_ids"] = [
        value.strip() for value in board_fit_camera_ids.split(",")
        if value.strip()]
if calib_dir:
    record["calib_dir"] = calib_dir
if c2r_npy:
    record["c2r_npy"] = c2r_npy
record["scene_mode"] = scene_mode
record["socket_perception_mode"] = os.environ.get(
    "PRECISION_SOCKET_PERCEPTION_MODE", "iou")
if scene_mode == "board_free":
    record["table_surface_z_m"] = float(table_z)
    plane = (json.loads(Path(table_config).read_text(encoding="utf-8"))
             if table_config else {})
    record["table_surface_point_robot_m"] = plane.get(
        "plane_point_robot_m", [0.0, 0.0, float(table_z)])
    record["table_surface_normal_robot"] = plane.get(
        "normal_robot", [0.0, 0.0, 1.0])
    for key in ("board_id", "minimum_board_corners", "board_capture_phase",
                "board_fit_camera_ids"):
        record.pop(key, None)
record["evidence_dir"] = str(Path(sys.argv[2]).with_suffix(".evidence"))
Path(sys.argv[2]).write_text(json.dumps(record), encoding="utf-8")
PY
  "$CHECK_PY" demo/precision-insertion/run_live.py --preflight \
    --launch-config "$CHECK_LAUNCH" --endpoint-catalog "$CATALOG" \
    --robot-config "$ROBOT" --xy-estimator "$PRECISION_XY_ESTIMATOR" \
    --same-trial-alignment-source \
    "${PRECISION_SAME_TRIAL_ALIGNMENT_SOURCE:-endpoint}"
  exit
fi

RUN_TAG=${PRECISION_RUN_TAG:-"$(date +%Y%m%d_%H%M%S_%N)_$$"}
PIPELINE_OUTPUT_DIR=
if [[ -n "$RUN_OUTPUT_ROOT" ]]; then
  LAUNCH_DIR="$RUN_OUTPUT_ROOT/_control/$RUN_TAG"
  PIPELINE_OUTPUT_DIR="$RUN_OUTPUT_ROOT/precision-insertion/$END_EFFECTOR/precision_key_cylinder_r15_h80/_pipeline_runs/$RUN_TAG"
  mkdir -p "$(dirname -- "$PIPELINE_OUTPUT_DIR")"
else
  # Legacy AutoDex invocation retains its original stage-local launch path.
  LAUNCH_DIR="$STAGE/runs/live_${SCENE_MODE}_gap${GAP_MM}"
fi
mkdir -p "$LAUNCH_DIR"
CAPTURE_ROOT="$LAUNCH_DIR/raw_captures"
mkdir -p "$CAPTURE_ROOT"
# Board registration is profile-local. Keep one tiny board description next
# to this run's raw captures instead of sending captures back into the static
# runtime asset directory.
if [[ "$SCENE_MODE" == charuco_board && -f "$STAGE/charuco_board9.json" ]]; then
  cp -f "$STAGE/charuco_board9.json" "$CAPTURE_ROOT/charuco_board9.json"
fi
LAUNCH="$LAUNCH_DIR/launch_$RUN_TAG.json"
"$CHECK_PY" - "$LAUNCH_TEMPLATE" "$LAUNCH" "$RUN_TAG" "$GAP_MM" \
  "${PRECISION_REUSE_SESSION_EVIDENCE:-}" "$LAUNCH_DIR" "$SCENE_MODE" "$TABLE_SURFACE_Z_M" \
  "$TABLE_PLANE_CONFIG" "$CAPTURE_ROOT" "$CAMERA_IDS" "$BOARD_FIT_CAMERA_IDS" \
  "$CALIB_DIR" "$C2R_NPY" <<'PY'
import json
import os
from pathlib import Path
import sys

template, output, run_tag = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
gap_mm, reused_evidence, launch_dir = int(sys.argv[4]), sys.argv[5], Path(sys.argv[6])
scene_mode, table_z, table_config, capture_root = sys.argv[7:11]
camera_ids, board_fit_camera_ids, calib_dir, c2r_npy = sys.argv[11:15]
record = json.loads(template.read_text(encoding="utf-8"))
record["mode"] = {"family": "cylinder", "gap_mm": gap_mm}
if camera_ids:
    record["camera_ids"] = [value.strip() for value in camera_ids.split(",")
                            if value.strip()]
if board_fit_camera_ids:
    record["board_fit_camera_ids"] = [
        value.strip() for value in board_fit_camera_ids.split(",")
        if value.strip()]
if calib_dir:
    record["calib_dir"] = calib_dir
if c2r_npy:
    record["c2r_npy"] = c2r_npy
record["capture_root"] = capture_root
record["scene_mode"] = scene_mode
record["socket_perception_mode"] = os.environ.get(
    "PRECISION_SOCKET_PERCEPTION_MODE", "iou")
if scene_mode == "board_free":
    record["table_surface_z_m"] = float(table_z)
    plane = (json.loads(Path(table_config).read_text(encoding="utf-8"))
             if table_config else {})
    record["table_surface_point_robot_m"] = plane.get(
        "plane_point_robot_m", [0.0, 0.0, float(table_z)])
    record["table_surface_normal_robot"] = plane.get(
        "normal_robot", [0.0, 0.0, 1.0])
    for key in ("board_id", "minimum_board_corners", "board_capture_phase",
                "board_fit_camera_ids"):
        record.pop(key, None)
fresh_evidence = launch_dir / f"session_evidence_{run_tag}"
if fresh_evidence.exists():
    raise FileExistsError(f"session evidence already exists: {fresh_evidence}")
if not fresh_evidence.parent.is_dir():
    raise FileNotFoundError(f"session evidence parent is missing: {fresh_evidence.parent}")
record["evidence_dir"] = str(fresh_evidence)
with output.open("x", encoding="utf-8") as stream:
    json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
    stream.write("\n")
print(f"[pipeline] launch config: {output}")
if reused_evidence:
    print(f"[pipeline] saved socket evidence: {reused_evidence}")
    print(f"[pipeline] launch evidence path unused: {fresh_evidence}")
else:
    print(f"[pipeline] fresh evidence: {fresh_evidence}")
PY

echo "[pipeline] using existing camera, perception and Franka services"
echo "[pipeline] end effector: $END_EFFECTOR"
echo "[pipeline] VLM camera IDs: $PRECISION_VLM_CAMERA_IDS"
echo "[pipeline] failed-trial XY estimator: $PRECISION_XY_ESTIMATOR"
echo "[pipeline] same-trial alignment source: ${PRECISION_SAME_TRIAL_ALIGNMENT_SOURCE:-endpoint}"
echo "[pipeline] corrected axial fallback depth: ${PRECISION_SAME_TRIAL_AXIAL_FALLBACK_DEPTH_MM:-10} mm"
echo "[pipeline] next-trial XY update weight: $XY_UPDATE_WEIGHT"
if [[ "$MODE" == --run && "$PRECISION_XY_ESTIMATOR" == tracked_tip ]]; then
  bash demo/precision-insertion/manage_robot_pc_services.sh check-tracker
fi
EXTRA_ARGS=()
EXTRA_ARGS+=(--label-mode "$LABEL_MODE")
if [[ -n "$PIPELINE_OUTPUT_DIR" ]]; then
  EXTRA_ARGS+=(--output-dir "$PIPELINE_OUTPUT_DIR")
fi
if [[ -n ${PRECISION_MAX_STEPS:-} ]]; then
  EXTRA_ARGS+=(--max-steps "$PRECISION_MAX_STEPS")
fi
if [[ -n ${PRECISION_SAME_TRIAL_XY_TOLERANCE_MM:-} ]]; then
  EXTRA_ARGS+=(--same-trial-xy-tolerance-mm "$PRECISION_SAME_TRIAL_XY_TOLERANCE_MM")
  EXTRA_ARGS+=(--same-trial-max-step-mm "${PRECISION_SAME_TRIAL_MAX_STEP_MM:-3}")
  EXTRA_ARGS+=(--same-trial-axial-fallback-depth-mm \
    "${PRECISION_SAME_TRIAL_AXIAL_FALLBACK_DEPTH_MM:-10}")
  if [[ -n ${PRECISION_SAME_TRIAL_AXIS_TOLERANCE_DEG:-} ]]; then
    EXTRA_ARGS+=(--same-trial-axis-tolerance-deg \
      "$PRECISION_SAME_TRIAL_AXIS_TOLERANCE_DEG")
    EXTRA_ARGS+=(--same-trial-max-tilt-step-deg \
      "${PRECISION_SAME_TRIAL_MAX_TILT_STEP_DEG:-3}")
  fi
fi
if [[ -n ${PRECISION_SAME_TRIAL_XY_TOLERANCE_MM:-} &&
      -n ${PRECISION_SAME_TRIAL_OBSERVATION_RAISE_MM:-} ]]; then
  EXTRA_ARGS+=(--same-trial-observation-raise-mm \
    "$PRECISION_SAME_TRIAL_OBSERVATION_RAISE_MM")
fi
if [[ -n ${PRECISION_SAME_TRIAL_XY_TOLERANCE_MM:-} &&
      -n ${PRECISION_SAME_TRIAL_OBSERVATION_LATERAL_MM:-} ]]; then
  EXTRA_ARGS+=(--same-trial-observation-lateral-mm \
    "$PRECISION_SAME_TRIAL_OBSERVATION_LATERAL_MM")
  EXTRA_ARGS+=(--same-trial-observation-lateral-attempts \
    "${PRECISION_SAME_TRIAL_OBSERVATION_LATERAL_ATTEMPTS:-1}")
fi
if [[ -n ${PRECISION_SAME_TRIAL_XY_TOLERANCE_MM:-} &&
      -n ${PRECISION_SAME_TRIAL_OBSERVATION_YAW_DEG:-} ]]; then
  EXTRA_ARGS+=(--same-trial-observation-yaw-deg \
    "$PRECISION_SAME_TRIAL_OBSERVATION_YAW_DEG")
fi
EXTRA_ARGS+=(--same-trial-alignment-source \
  "${PRECISION_SAME_TRIAL_ALIGNMENT_SOURCE:-endpoint}")
if [[ "$LABEL_MODE" == manual ]]; then
  EXTRA_ARGS+=(--annotator "${PRECISION_ANNOTATOR:-Hyunsu Go}")
fi
if [[ "$MODE" == --plan-only ]]; then
  EXTRA_ARGS+=(--stop-after-planning)
fi
if [[ -n ${PRECISION_REUSE_SESSION_EVIDENCE:-} ]]; then
  EXTRA_ARGS+=(--reuse-session-evidence "$PRECISION_REUSE_SESSION_EVIDENCE")
fi
if [[ ${PRECISION_KEY_ALREADY_PLACED:-0} == 1 ]]; then
  EXTRA_ARGS+=(--key-already-placed)
fi
if [[ ${PRECISION_EXTRACT_AFTER_SUCCESS:-0} == 1 ]]; then
  EXTRA_ARGS+=(--extract-after-success)
fi
if [[ -n ${PRECISION_INITIAL_CANDIDATE:-} ]]; then
  EXTRA_ARGS+=(--initial-candidate "$PRECISION_INITIAL_CANDIDATE")
fi
if [[ ${PRECISION_FIXED_CANDIDATE:-0} == 1 ]]; then
  EXTRA_ARGS+=(--fixed-candidate)
fi
if [[ -n ${PRECISION_EXCLUDED_CANDIDATES:-} ]]; then
  IFS=, read -ra excluded_candidates <<< "$PRECISION_EXCLUDED_CANDIDATES"
  for excluded_candidate in "${excluded_candidates[@]}"; do
    EXTRA_ARGS+=(--exclude-candidate "$excluded_candidate")
  done
fi
exec "$PY" demo/precision-insertion/run_live.py \
  --launch-config "$LAUNCH" --endpoint-catalog "$CATALOG" \
  --integration "${PRECISION_INTEGRATION_FACTORY:-precision_insertion.franka_integration:factory}" \
  --robot-config "$ROBOT" \
  --init-port-mask 15006 --init-port-pose 15007 --init-port-cmd 16893 \
  --xy-update-weight "$XY_UPDATE_WEIGHT" --xy-estimator "$PRECISION_XY_ESTIMATOR" \
  --enable-robot-motion "${EXTRA_ARGS[@]}"
