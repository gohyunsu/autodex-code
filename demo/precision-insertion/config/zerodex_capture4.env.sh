# ZeroDex capture4/kds-Z790 machine profile. Source from a shell before
# starting the namespaced capture4 manager, or let run_zerodex_capture4.sh
# source it. Each setting can be overridden by the caller's environment.
# Resolve relative to this file so the profile follows a separate checkout.
precision_profile_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
precision_profile_root=$(cd -- "$precision_profile_dir/../../.." && pwd)

export PRECISION_REPO_ROOT=${PRECISION_REPO_ROOT:-$precision_profile_root}
export PRECISION_END_EFFECTOR=${PRECISION_END_EFFECTOR:-robotiq_2f85}
export PRECISION_STAGE_POLICY=${PRECISION_STAGE_POLICY:-$precision_profile_root/demo/precision-insertion/config/zerodex_capture4_stage_policy.json}
export PRECISION_LOCAL_PROJECT_ROOT=${PRECISION_LOCAL_PROJECT_ROOT:-$HOME/precision_insertion_project}
# This rig's NAS namespace is fixed rather than caller-overridable. Local
# restored copies are still allowed because they do not resolve below this
# NAS mount.
export PRECISION_NAS_MOUNT_ROOT=/mnt/paradex2
export PRECISION_ALLOWED_NAS_ROOT=/mnt/paradex2/hyunsu
export PRECISION_LEGACY_ASSET_ROOTS=${PRECISION_LEGACY_ASSET_ROOTS:-$HOME/shared_data/AutoDex:/home/robot/shared_data/AutoDex:$HOME/NAS-ParaDex2/AutoDex}
export PRECISION_NAS_PROJECT_ROOT=${PRECISION_NAS_PROJECT_ROOT:-/mnt/paradex2/hyunsu/precision_insertion}
export PRECISION_REQUIRE_LOCAL_RUNTIME_INPUTS=1
export PRECISION_REQUIRE_LOCAL_RUNTIME_WRITES=1
# Live episodes are write-local by contract.  This flag also suppresses the
# legacy GoTrack daemon's end-of-run debug-crop rsync; NAS publication is an
# explicit post-run operation through upload_zerodex_recording.py.
export PRECISION_LIVE_LOCAL_ONLY=1
source "$precision_profile_dir/zerodex_capture4_calibration.env.sh"
# The support plane was measured once with the temporary ChArUco board.  Live
# board-free sessions consume the saved plane and do not require the board to
# remain in the workspace.  Keep this in the machine profile so both the
# profile wrapper and a directly sourced run_robot_pc.sh resolve the same
# measured surface.
export PRECISION_TABLE_PLANE_CONFIG=${PRECISION_TABLE_PLANE_CONFIG:-$PRECISION_LOCAL_PROJECT_ROOT/calibration/table_plane/current/table_plane.json}
# Live execution never falls back to NAS. Materialize the immutable runtime
# once with materialize_zerodex_local_runtime.py; NAS is only a source for that
# explicit preparation step and for a separate post-run upload.
precision_local_shared="$PRECISION_LOCAL_PROJECT_ROOT/runtime/active_shared_data"
export PRECISION_SHARED_ROOT=${PRECISION_SHARED_ROOT:-$precision_local_shared}
# The AutoDex directory name inside this project is the v8 asset schema.
# This profile never reads or writes the old ~/shared_data/AutoDex tree.
export PRECISION_STAGE_ROOT=${PRECISION_STAGE_ROOT:-$PRECISION_SHARED_ROOT/AutoDex/precision_insertion/zerodex_capture4}
export PRECISION_ROBOT_CONFIG=${PRECISION_ROBOT_CONFIG:-$PRECISION_STAGE_ROOT/franka_runtime.json}
export PRECISION_RUN_OUTPUT_ROOT=${PRECISION_RUN_OUTPUT_ROOT:-$PRECISION_LOCAL_PROJECT_ROOT/runs/zerodex_capture4}
export PRECISION_RECORDING_RECEIPT_ROOT=${PRECISION_RECORDING_RECEIPT_ROOT:-$PRECISION_RUN_OUTPUT_ROOT/_recording_receipts}
export PRECISION_PARADEX_ROOT=${PRECISION_PARADEX_ROOT:-$HOME/precision_insertion_project/vendor/paradex}
# The live importer uses the project-owned ParaDex working tree above. The
# reproducible NAS builder instead needs a real Git object database so it can
# archive an exact commit. Keep those roles explicit: the vendor copy may
# intentionally omit .git, and this source checkout is never added to the live
# Python path by this profile.
export PRECISION_PARADEX_SOURCE_REPO=${PRECISION_PARADEX_SOURCE_REPO:-$HOME/paradex}
# The older development/zerodex_capture4 path on this workstation is a NAS
# symlink. Use a distinct local-only tree so camera-only diagnostics cannot
# silently write through that historical link.
export PRECISION_DEV_ROOT=${PRECISION_DEV_ROOT:-$PRECISION_LOCAL_PROJECT_ROOT/local_runtime/development/zerodex_capture4}
export PRECISION_TIMING_LOCAL_ROOT=${PRECISION_TIMING_LOCAL_ROOT:-/tmp/precision-insertion-timing}
export PRECISION_RECORDING_TRIGGER_ROOT=${PRECISION_RECORDING_TRIGGER_ROOT:-/tmp/precision-insertion-recording}
# Continue the human-reviewed episode collection on this rig. VLM answers are
# still stored beside manual labels; callers can explicitly choose vlm_only.
export PRECISION_LABEL_MODE=${PRECISION_LABEL_MODE:-manual}
# ZeroDex runs reobserve and correct XY at pre-insertion by default. An
# explicitly empty value disables this mode for a baseline run.
export PRECISION_SAME_TRIAL_XY_TOLERANCE_MM=${PRECISION_SAME_TRIAL_XY_TOLERANCE_MM-1.0}
# Take a new image after each held-key correction; one correction may move up
# to 10 mm, while the loop has no cumulative XY cap.
export PRECISION_SAME_TRIAL_MAX_STEP_MM=${PRECISION_SAME_TRIAL_MAX_STEP_MM-10}
# If the corrected 20 mm endpoint/path does not plan, retry the same measured
# hold at this shallower insertion depth.  Keep it explicit in the run profile
# rather than burying the experiment setting in Python control code.
export PRECISION_SAME_TRIAL_AXIAL_FALLBACK_DEPTH_MM=${PRECISION_SAME_TRIAL_AXIAL_FALLBACK_DEPTH_MM-10}
export PRECISION_SAME_TRIAL_ALIGNMENT_SOURCE=${PRECISION_SAME_TRIAL_ALIGNMENT_SOURCE-endpoint}
# Align the symmetry-reduced cylinder axis in the same photograph/move/
# rephotograph loop. These values are convergence and motion-step settings,
# not extra grasp/insertion rejection criteria.
export PRECISION_SAME_TRIAL_AXIS_TOLERANCE_DEG=${PRECISION_SAME_TRIAL_AXIS_TOLERANCE_DEG-1}
export PRECISION_SAME_TRIAL_MAX_TILT_STEP_DEG=${PRECISION_SAME_TRIAL_MAX_TILT_STEP_DEG-3}
# A straight raise still leaves the downward-facing key tip hidden in all
# four calibrated views of the saved 5/10 mm holds. Keep this extra motion
# opt-in until a raised live snapshot demonstrates a usable metric point.
export PRECISION_SAME_TRIAL_OBSERVATION_RAISE_MM=${PRECISION_SAME_TRIAL_OBSERVATION_RAISE_MM-0}
# An optional cylinder observation turn can be tried after no metric point is
# found. Sixty degrees planned in saved 5 and 10 mm episodes; live visibility
# is unknown, so keep it off until a photographed A/B comparison is intended.
export PRECISION_SAME_TRIAL_OBSERVATION_YAW_DEG=${PRECISION_SAME_TRIAL_OBSERVATION_YAW_DEG-0}
# If the key end is not measurable above the socket, make one short active
# observation move in the socket plane.  The direction is ranked from all
# calibrated cameras for key/rim pixel separation; the key returns before
# insertion.  This is an observation action, not a random insertion search.
export PRECISION_SAME_TRIAL_OBSERVATION_LATERAL_MM=${PRECISION_SAME_TRIAL_OBSERVATION_LATERAL_MM-10}
export PRECISION_SAME_TRIAL_OBSERVATION_LATERAL_ATTEMPTS=${PRECISION_SAME_TRIAL_OBSERVATION_LATERAL_ATTEMPTS-1}
# Contact behavior is an experiment-mode choice, not a task-success label.
# `retreat` verifies recovery by reversing the actually visited axial path.
# Repeated collections can explicitly set `release_and_continue`: a 12 N
# incremental force stop is recorded, the stationary gripper opens at that
# pose, and final clear-view observation continues independently.
export PRECISION_FORCE_LIMIT_ACTION=${PRECISION_FORCE_LIMIT_ACTION:-retreat}
export PRECISION_EXTRA_PYTHONPATH=${PRECISION_EXTRA_PYTHONPATH:-$precision_profile_root/demo/precision-insertion/compat}
export PRECISION_PLANNER_PY=${PRECISION_PLANNER_PY:-$HOME/.venvs/precision-vlm/bin/python}
export PRECISION_CHECK_PY=${PRECISION_CHECK_PY:-$PRECISION_PLANNER_PY}
export PRECISION_SAM_PYTHON=${PRECISION_SAM_PYTHON:-$PRECISION_PLANNER_PY}
precision_local_sam="$HOME/precision_insertion_project/cache/models/sam3.pt"
export PRECISION_SAM_CHECKPOINT=${PRECISION_SAM_CHECKPOINT:-$precision_local_sam}
precision_local_qwen="$PRECISION_LOCAL_PROJECT_ROOT/cache/models/Qwen3-VL-2B-Instruct"
export PRECISION_VLM_MODEL_ID=${PRECISION_VLM_MODEL_ID:-$precision_local_qwen}
export PRECISION_FR3_INSPIRE_URDF=${PRECISION_FR3_INSPIRE_URDF:-$precision_profile_root/autodex/planner/src/curobo/content/assets/robot/fr3_inspire_description/fr3_inspire.urdf}
export PRECISION_FR3_GRIPPER_URDF=${PRECISION_FR3_GRIPPER_URDF:-$precision_profile_root/autodex/planner/src/curobo/content/assets/robot/fr3_gripper_description/fr3_gripper.urdf}
export PRECISION_FR3_ROBOTIQ_URDF=${PRECISION_FR3_ROBOTIQ_URDF:-$precision_profile_root/autodex/planner/src/curobo/content/assets/robot/fr3_robotiq_2f85_description/fr3_robotiq_2f85.urdf}
# Resolve the planner's cuRobo copy before the BODex copy on this profile.
export PRECISION_CUROBO_PYTHONPATH=${PRECISION_CUROBO_PYTHONPATH:-$precision_profile_root/autodex/planner/src}

export PRECISION_CAPTURE4_SSH_HOST=${PRECISION_CAPTURE4_SSH_HOST:-capture4@147.46.219.136}
export PRECISION_CAPTURE4_SSH_PORT=${PRECISION_CAPTURE4_SSH_PORT:-77}
# Four-view SAM3 batching exceeds capture4's 16 GB GPU once FoundPose and
# continuous MV-GoTrack are resident.  Sequential SAM keeps the same four-view
# request/provenance while avoiding the transient batch allocation peak.
export PRECISION_SAM3_BATCH=${PRECISION_SAM3_BATCH:-0}
export PRECISION_CAPTURE4_IP=${PRECISION_CAPTURE4_IP:-147.46.219.136}
export PRECISION_CAPTURE4_HOME=${PRECISION_CAPTURE4_HOME:-/home/capture4}
export PRECISION_CAPTURE4_ADAPTER_DIR=${PRECISION_CAPTURE4_ADAPTER_DIR:-$PRECISION_CAPTURE4_HOME/precision_insertion_capture4_20261027}
export PRECISION_CAPTURE4_ASSET_ROOT=${PRECISION_CAPTURE4_ASSET_ROOT:-$PRECISION_CAPTURE4_ADAPTER_DIR/cache/shared_data}
# Keep the project NAS view for one-time deployment/materialization only.
export PRECISION_CAPTURE4_PROJECT_ROOT=${PRECISION_CAPTURE4_PROJECT_ROOT:-$PRECISION_CAPTURE4_HOME/shared_data/hyunsu/precision_insertion}
# Any capture fallback and tracker session created while the pipeline is live
# belongs on capture4's local NVMe, never under its NFS-mounted shared_data.
export PRECISION_CAPTURE4_RUNTIME_ROOT=${PRECISION_CAPTURE4_RUNTIME_ROOT:-$PRECISION_CAPTURE4_ADAPTER_DIR/local_runtime/main_mirror}
# The capture4 rig is a shared, continuously running camera service owned by
# its teleoperation controller. Precision insertion reads the same SHM frames
# and health PUB without registering, rearming, stopping, or changing it.
export PRECISION_ATTACH_CAMERAS=${PRECISION_ATTACH_CAMERAS:-1}
export PRECISION_ZERODEX_FR3_FCI_IP=${PRECISION_ZERODEX_FR3_FCI_IP:-172.16.1.11}
export PRECISION_ZERODEX_DAEMON_HOST=${PRECISION_ZERODEX_DAEMON_HOST:-127.0.0.1}
# Socket/key initialization runs on the workstation GPU. The orchestrator
# still labels this endpoint "capture4", so override its REQ/PUB address
# instead of falling back to capture4's camera-service IP.
export PRECISION_INIT_DAEMON_IPS=${PRECISION_INIT_DAEMON_IPS:-$PRECISION_ZERODEX_DAEMON_HOST}
export PRECISION_ROBOTIQ_HOST=${PRECISION_ROBOTIQ_HOST:-147.46.219.136}
export PRECISION_ROBOTIQ_COMMAND_PORT=${PRECISION_ROBOTIQ_COMMAND_PORT:-5565}
export PRECISION_ROBOTIQ_STATE_PORT=${PRECISION_ROBOTIQ_STATE_PORT:-5566}
# Match the commissioned ZeroDex teleoperation profile. These are Robotiq
# register values (0..255), not extra task-success thresholds.
export PRECISION_ROBOTIQ_SPEED=${PRECISION_ROBOTIQ_SPEED:-255}
export PRECISION_ROBOTIQ_FORCE=${PRECISION_ROBOTIQ_FORCE:-255}
# Use the same planned paths with a shorter playback duration on this demo
# rig.  The inherited AutoDex default is 0.4; 0.6 remains below the planner's
# nominal rate and applies uniformly while the key is held.
export PRECISION_OBJECT_MOTION_SPEED_SCALE=${PRECISION_OBJECT_MOTION_SPEED_SCALE:-0.6}
export PRECISION_CLEAR_VIEW_STREAM_SPEED=${PRECISION_CLEAR_VIEW_STREAM_SPEED:-0.4}
# Keep the capture4 tracker process warm between episodes.  Its manager
# reinitializes the object pose in place, avoiding model/process startup on
# every repeated trial.  The explicit service stop command still owns cleanup.
export PRECISION_MVGOTRACK_STOP_ON_CLOSE=${PRECISION_MVGOTRACK_STOP_ON_CLOSE:-0}
# Keep continuous tracking active from FoundPose initialization through the
# transfer, then re-optimize all four views at every stopped correction pose.
# The initializer is propagated with measured wrist FK; this prevents an
# occlusion-corrupted temporal prior from becoming a large XY/tilt command.
# It adds no score threshold or task-failure condition.
export PRECISION_MVGOTRACK_CHECKPOINT_REINIT=${PRECISION_MVGOTRACK_CHECKPOINT_REINIT:-1}
export PRECISION_CAPTURE4_CAMERA_IDS=${PRECISION_CAPTURE4_CAMERA_IDS:-26053248,25322639,25305462,25322642}
# Feed all commissioned cameras into ChArUco triangulation. That estimator
# already refits each corner after reprojection outlier removal; the later
# socket-only fit independently records its per-capture centre inliers. Do not
# encode a permanent camera blacklist in the machine profile.
export PRECISION_BOARD_FIT_CAMERA_IDS=${PRECISION_BOARD_FIT_CAMERA_IDS:-$PRECISION_CAPTURE4_CAMERA_IDS}
export PRECISION_VLM_CAMERA_IDS=${PRECISION_VLM_CAMERA_IDS:-26053248,25322639,25305462,25322642}
# Socket-only pose fitting estimates the fixture pose but never selects later
# visual inputs.  Every commissioned camera reaches the key endpoint and final
# label pipelines unless an explicit experiment sets FINAL_VLM_CAMERA_IDS.
export PRECISION_VISIBLE_GRIP_CAMERA_IDS=${PRECISION_VISIBLE_GRIP_CAMERA_IDS:-$PRECISION_VLM_CAMERA_IDS}

# Existing local CUDA headers are needed by nvdiffrast's first-use build.
export CUDA_HOME=${CUDA_HOME:-$HOME/miniconda3/envs/autodex_bodex}
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.6}
export MAX_JOBS=${MAX_JOBS:-4}
precision_cuda_headers="$CUDA_HOME/lib/python3.10/site-packages/nvidia"
for precision_header_dir in cuda_runtime cusparse cublas cusolver; do
  precision_include="$precision_cuda_headers/$precision_header_dir/include"
  if [[ -d "$precision_include" ]]; then
    export CPATH="$precision_include${CPATH:+:$CPATH}"
  fi
done
unset precision_profile_dir precision_profile_root precision_cuda_headers precision_header_dir precision_include precision_local_sam precision_local_qwen precision_local_shared
