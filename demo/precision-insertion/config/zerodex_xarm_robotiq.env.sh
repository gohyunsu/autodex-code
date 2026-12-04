#!/usr/bin/env bash
# ZeroDex bimanual task-side profile: xArm6 + Robotiq 2F-85.
# Pass this file through PRECISION_SYSTEM_PROFILE. The ordinary capture4
# profile is sourced afterwards and fills only values not selected here.

precision_xarm_profile_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
precision_xarm_profile_root=$(cd -- "$precision_xarm_profile_dir/../../.." && pwd)
precision_xarm_handeye_root=${PRECISION_XARM_HANDEYE_ROOT:-/home/hyunsu/shared_data/handeye_calibration_jisoo/20261204_233337_xarm/0}

export PRECISION_ROBOT_ARM=xarm
export PRECISION_END_EFFECTOR=robotiq_2f85
export PRECISION_XARM_IP=${PRECISION_XARM_IP:-192.168.1.196}
export PRECISION_PARADEX_ROOT=${PRECISION_PARADEX_ROOT:-/home/hyunsu/paradex_jisoo}
export PRECISION_INTEGRATION_FACTORY=precision_insertion.zerodex_xarm_integration:factory
export PRECISION_SOCKET_PERCEPTION_MODE=${PRECISION_SOCKET_PERCEPTION_MODE:-ignore_sil_loss}
export PRECISION_KEY_POSE_MODE=${PRECISION_KEY_POSE_MODE:-autodex_multiview}
export PRECISION_ROBOT_CONFIG=${PRECISION_ROBOT_CONFIG:-$precision_xarm_profile_dir/xarm_robotiq_runtime.json}
export PRECISION_XARM_ROBOTIQ_URDF=${PRECISION_XARM_ROBOTIQ_URDF:-$precision_xarm_profile_root/autodex/planner/src/curobo/content/assets/robot/xarm_robotiq_2f85_description/xarm_robotiq_2f85.urdf}
export PRECISION_CALIB_DIR=${PRECISION_CALIB_DIR:-$precision_xarm_handeye_root/cam_param}
export PRECISION_C2R_NPY=${PRECISION_C2R_NPY:-$precision_xarm_handeye_root/C2R.npy}
export PRECISION_CAPTURE4_CAMERA_IDS=${PRECISION_CAPTURE4_CAMERA_IDS:-25322642,25305462,25322639,26053248}
export PRECISION_BOARD_FIT_CAMERA_IDS=${PRECISION_BOARD_FIT_CAMERA_IDS:-$PRECISION_CAPTURE4_CAMERA_IDS}
export PRECISION_VLM_CAMERA_IDS=${PRECISION_VLM_CAMERA_IDS:-$PRECISION_CAPTURE4_CAMERA_IDS}
export PRECISION_VISIBLE_GRIP_CAMERA_IDS=${PRECISION_VISIBLE_GRIP_CAMERA_IDS:-$PRECISION_CAPTURE4_CAMERA_IDS}

unset precision_xarm_profile_dir precision_xarm_profile_root precision_xarm_handeye_root
