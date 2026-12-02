# Opt-in moving-socket experiment. The ordinary MV-GoTrack profile remains
# fixed-socket by default; this profile selects the native multi-object v2
# stream and online relative key/socket correction.
precision_experiment_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$precision_experiment_dir/mvgotrack_axis_alignment_capture4.env.sh"
unset precision_experiment_dir

export PRECISION_SOCKET_TRACKING_MODE=online

# Three-frame center/axis average suppresses isolated tracker jitter.
export PRECISION_MOVING_SOCKET_FILTER_FRAMES=${PRECISION_MOVING_SOCKET_FILTER_FRAMES:-3}

# Keep the existing experiment alignment tolerances. They are used both for
# pre-insertion alignment and for deciding whether descent must be retried.
export PRECISION_MVGOTRACK_ENDPOINT=${PRECISION_MVGOTRACK_ENDPOINT:-tcp://147.46.219.136:5591}
