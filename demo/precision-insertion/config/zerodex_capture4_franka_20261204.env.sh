# Franka/Robotiq overlay after the 2026-12-04 robot-base relocation.
# run_zerodex_capture4.sh sources the common capture4 machine profile later.
precision_relocation_gap=${PRECISION_GAP_MM:-1}
precision_gap_profile="$HOME/precision_insertion_project/runtime/gap${precision_relocation_gap}_robotiq_rtx3090.env.sh"
if [[ ! -f $precision_gap_profile ]]; then
  echo "missing gap profile: $precision_gap_profile" >&2
  return 2
fi
source "$precision_gap_profile"
export PRECISION_ROBOT_ARM=franka
export PRECISION_END_EFFECTOR=robotiq_2f85
# Use unconstrained FoundPose/multiview pose refinement. The ignore-sil-loss
# mode removes the admission threshold only; it does not replace the 6D fit
# with a table-normal heuristic.
export PRECISION_SOCKET_PERCEPTION_MODE=${PRECISION_SOCKET_PERCEPTION_MODE:-ignore_sil_loss}
export PRECISION_CALIB_DIR="$HOME/shared_data/handeye_calibration_jisoo/20261204_225313_franka/0/cam_param"
export PRECISION_C2R_NPY="$HOME/shared_data/handeye_calibration_jisoo/20261204_225313_franka/0/C2R.npy"
export PRECISION_TABLE_PLANE_CONFIG="$HOME/precision_insertion_project/calibration/robot_relocation/20261204_225313_franka_corrected/table_plane.json"
unset precision_relocation_gap precision_gap_profile
