# Opt-in moving-socket experiment. The ordinary MV-GoTrack profile remains
# fixed-socket by default; this profile selects the native multi-object v2
# stream and online relative key/socket correction.
precision_experiment_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$precision_experiment_dir/mvgotrack_axis_alignment_capture4.env.sh"

# Reuse the physically exercised face-pad grasp from the upright repeat
# campaign.  The generic tracking profile intentionally leaves candidate
# selection pose-aware, but this moving-socket PoC compares tracking and
# correction rather than grasp choice.
export PRECISION_INITIAL_CANDIDATE=table/0/000
export PRECISION_FIXED_CANDIDATE=1
# The upright repeat campaign used the zero-degree symmetry gauge. Keep that
# exact face-pad relation instead of searching a new wrist gauge at each key
# position; moving-target trials study tracking/correction, not grasp choice.
export PRECISION_CYLINDER_YAW_GAUGES_DEG=0

unset precision_experiment_dir

export PRECISION_SOCKET_TRACKING_MODE=online

# A nine-frame center/axis average covers the stationary-socket excursions
# measured in the first physical moving-target trial.  At the tracker rate it
# adds only a short lag; a genuinely moved socket is still followed after it
# stops, while 1--2 frame centre/axis spikes no longer trigger retreat loops.
export PRECISION_MOVING_SOCKET_FILTER_FRAMES=${PRECISION_MOVING_SOCKET_FILTER_FRAMES:-9}

# Keep the existing experiment alignment tolerances. They are used both for
# pre-insertion alignment and for deciding whether descent must be retried.
export PRECISION_MVGOTRACK_ENDPOINT=${PRECISION_MVGOTRACK_ENDPOINT:-tcp://147.46.219.136:5591}
