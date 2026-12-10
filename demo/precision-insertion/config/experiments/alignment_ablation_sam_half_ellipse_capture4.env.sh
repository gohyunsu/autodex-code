# Alignment ablation B: the pre-MV-GoTrack image heuristic. Qwen localizes
# the distal face ROI and SAM3 fits its half ellipse in saved multi-view
# pre-insertion images. No continuous key tracker is started.
export PRECISION_XY_ESTIMATOR=sam_half_ellipse
export PRECISION_SAME_TRIAL_ALIGNMENT_SOURCE=endpoint
export PRECISION_SAME_TRIAL_XY_TOLERANCE_MM=1.0
export PRECISION_SAME_TRIAL_MAX_STEP_MM=10
export PRECISION_SAME_TRIAL_AXIS_TOLERANCE_DEG=1
export PRECISION_SAME_TRIAL_MAX_TILT_STEP_DEG=3
export PRECISION_SAME_TRIAL_OBSERVATION_RAISE_MM=0
export PRECISION_SAME_TRIAL_OBSERVATION_LATERAL_MM=0
export PRECISION_SAME_TRIAL_OBSERVATION_YAW_DEG=0
export PRECISION_PRELOAD_VLM=1
# Match the nominal condition with all four capture4 views, while allowing a pose from two visible views.
export PRECISION_KEY_MINIMUM_ACCEPTED_VIEWS=2
