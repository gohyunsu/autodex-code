# Continuous 6D key tracking on capture4.  This profile changes only the
# estimator and same-trial correction controls; task success remains the
# existing release/clear-view VLM label.  Candidate selection stays pose-aware:
# the Robotiq catalog has distinct deterministic end-down and side-down grasps,
# so this general tracking mode must not inherit the old Inspire-only fixed
# candidate from the repeatability experiment.
export PRECISION_GAP_MM=${PRECISION_GAP_MM:-5}

export PRECISION_CAPTURE4_CAMERA_IDS=26053248,25322639,25305462,25322642
export PRECISION_BOARD_FIT_CAMERA_IDS=26053248,25322639,25322642
# Tracking views are an independent experimental factor. Initial key/socket
# pose estimation and saved checkpoints continue to use all capture views.
export PRECISION_MVGOTRACK_CAMERA_IDS=${PRECISION_MVGOTRACK_CAMERA_IDS:-$PRECISION_CAPTURE4_CAMERA_IDS}
if [[ ${PRECISION_ROBOT_ARM:-franka} == xarm ]]; then
  export PRECISION_ENDPOINT_CATALOG=${PRECISION_ENDPOINT_CATALOG:-$PRECISION_STAGE_ROOT/recipient_gap${PRECISION_GAP_MM}_endpoint_catalog_xarm_robotiq_2f85.json}
elif [[ ${PRECISION_END_EFFECTOR:-inspire} == franka_gripper ]]; then
  export PRECISION_ENDPOINT_CATALOG=${PRECISION_ENDPOINT_CATALOG:-$PRECISION_STAGE_ROOT/recipient_gap${PRECISION_GAP_MM}_endpoint_catalog_franka_gripper.json}
elif [[ ${PRECISION_END_EFFECTOR:-inspire} == robotiq_2f85 ]]; then
  export PRECISION_ENDPOINT_CATALOG=${PRECISION_ENDPOINT_CATALOG:-$PRECISION_STAGE_ROOT/recipient_gap${PRECISION_GAP_MM}_endpoint_catalog_robotiq_2f85.json}
else
  export PRECISION_ENDPOINT_CATALOG=${PRECISION_ENDPOINT_CATALOG:-$PRECISION_STAGE_ROOT/recipient_gap${PRECISION_GAP_MM}_endpoint_catalog_straight.json}
fi
export PRECISION_XY_ESTIMATOR=mvgotrack
export PRECISION_SAME_TRIAL_ALIGNMENT_SOURCE=endpoint
# The machine profile is sourced before this experiment profile and therefore
# already owns generic 1 mm / 1 degree defaults. Use experiment-specific
# override variables so this profile actually replaces that generic value.
# At the 5 mm diametric gap, 1.5 mm centre error plus the lateral component of
# a 1 degree tilt over the 20 mm verification stroke remains below the
# 2.5 mm radial clearance. This avoids chasing sub-millimetre tracker jitter
# without loosening the physical insertion condition to the socket rim.
if [[ ${PRECISION_MVGOTRACK_APPLY_CORRECTION:-1} == 1 ]]; then
  export PRECISION_SAME_TRIAL_XY_TOLERANCE_MM=${PRECISION_MVGOTRACK_XY_TOLERANCE_MM:-1.5}
else
  # Keep the continuous tracker and its saved observations active, but do not
  # turn an uncommissioned tracked pose into a physical held-key correction.
  # The ordinary measured-FK transfer/insertion handoff remains unchanged.
  export PRECISION_SAME_TRIAL_XY_TOLERANCE_MM=
fi
export PRECISION_SAME_TRIAL_MAX_STEP_MM=${PRECISION_SAME_TRIAL_MAX_STEP_MM:-10}
export PRECISION_SAME_TRIAL_AXIS_TOLERANCE_DEG=${PRECISION_MVGOTRACK_AXIS_TOLERANCE_DEG:-1}
export PRECISION_SAME_TRIAL_MAX_TILT_STEP_DEG=${PRECISION_SAME_TRIAL_MAX_TILT_STEP_DEG:-3}
export PRECISION_SAME_TRIAL_OBSERVATION_RAISE_MM=0
export PRECISION_SAME_TRIAL_OBSERVATION_LATERAL_MM=0
export PRECISION_SAME_TRIAL_OBSERVATION_YAW_DEG=0

export PRECISION_MVGOTRACK_ENDPOINT=${PRECISION_MVGOTRACK_ENDPOINT:-tcp://147.46.219.136:5591}
export PRECISION_MVGOTRACK_SSH_HOST=${PRECISION_MVGOTRACK_SSH_HOST:-capture4@147.46.219.136}
export PRECISION_MVGOTRACK_SSH_PORT=${PRECISION_MVGOTRACK_SSH_PORT:-77}
export PRECISION_MVGOTRACK_REMOTE_MANAGER=${PRECISION_MVGOTRACK_REMOTE_MANAGER:-/home/capture4/precision_insertion_mvgotrack/manage_mvgotrack.py}
export PRECISION_MVGOTRACK_REMOTE_SESSION_ROOT=${PRECISION_MVGOTRACK_REMOTE_SESSION_ROOT:-/home/capture4/precision_insertion_mvgotrack/sessions}
export PRECISION_MVGOTRACK_TIMEOUT_S=${PRECISION_MVGOTRACK_TIMEOUT_S:-180}
