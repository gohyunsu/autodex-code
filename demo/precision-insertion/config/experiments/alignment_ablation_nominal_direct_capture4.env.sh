# Alignment ablation A: normal pickup/transfer/insertion planning, with no
# pre-insertion image correction and no continuous tracker.
export PRECISION_XY_ESTIMATOR=none
export PRECISION_SAME_TRIAL_XY_TOLERANCE_MM=
export PRECISION_SAME_TRIAL_AXIS_TOLERANCE_DEG=
export PRECISION_SAME_TRIAL_OBSERVATION_RAISE_MM=0
export PRECISION_SAME_TRIAL_OBSERVATION_LATERAL_MM=0
export PRECISION_SAME_TRIAL_OBSERVATION_YAW_DEG=0
export PRECISION_PRELOAD_VLM=0
# The normal experiment uses all four capture4 views, while allowing a pose from two visible views.
export PRECISION_KEY_MINIMUM_ACCEPTED_VIEWS=2
