# Online socket tracking mode

This is a separate, opt-in extension of the ZeroDex precision-insertion
pipeline. The released fixed-socket path remains the default:

    PRECISION_SOCKET_TRACKING_MODE=fixed

The moving-target profile selects:

    PRECISION_SOCKET_TRACKING_MODE=online

## Architecture

One capture4 MV-GoTrack process uses its native multi-object mode:

    four synchronized camera frames
                 |
         shared feature inference
                 |
         +-------+--------+
         |                |
      key IRLS        socket IRLS
         |                |
     pose/key       pose/socket
         +-------+--------+
            same frame_seq
                 |
       T_socket_key = inv(T_robot_socket) T_robot_key

This is preferable to two independent tracker processes. Camera acquisition,
decoding, visual feature inference, and frame identity are shared. Key and
socket still retain separate pose states, losses, and recovery inside
MV-GoTrack, so ambiguity in one object does not overwrite the other state.

The subscriber accepts a pair only when native-valid key and socket messages
have the same frame_seq. It does not add score, workspace, jump, age, or
retry-count gates.

The current socket center and signed opening axis use a three-frame temporal
mean by default. This removes isolated tracker jitter before applying the
existing alignment tolerances; it does not introduce a new failure condition.
The unobservable axial yaw is never averaged. The history length is configured
with `PRECISION_MOVING_SOCKET_FILTER_FRAMES`.

## Shared AutoDex-style pose perception

Both key and socket initialization use the same object-generic path:

1. SAM supplies one mask per admitted calibrated view.
2. FoundPose supplies SE(3) candidates from those views.
3. Each CAD candidate is projected into every admitted view.
4. Mean cross-view silhouette IoU selects the seed.
5. All admitted views jointly refine that seed.
6. `symmetry.json` is used only when comparing physical poses.

No symmetry means full SE(3); C-infinity removes only axial yaw; D-infinity
also identifies an end exchange; finite Cn symmetries enumerate their
equivalent rotations.  A declared symmetry centre is transformed before
translation errors are compared.  The old support-normal constrained body fit
remains an explicit compatibility mode, not the default path.

## Symmetry

The cylindrical key is reduced under D-infinity symmetry:

- axial yaw is not used;
- geometrically equivalent ends are signed using the planned insertion end;
- the insertion tip and unoriented shaft axis are retained.

The cylindrical socket is reduced under C-infinity symmetry:

- socket center and opening axis are retained;
- unobservable axial yaw is discarded;
- the opening-axis sign is anchored to the initial measured socket +Z;
- the remaining X/Y gauge is inherited from the initial socket pose.

All alignment is computed in the current tracked socket frame, not in the
session frozen socket frame.

## Runtime sequence

1. SAM3 + FoundPose measures the tabletop key once, as before.
2. The session socket measurement and accepted key pose initialize the two
   MV-GoTrack objects.
3. One capture4 tracker runs continuously before pickup and through lift,
   transfer, pre-insertion correction, and descent.
4. At each correction observation, one same-frame key/socket pair produces
   the full key-tip translation `[du, dv, dw]` and symmetry-reduced key-axis
   error in the current socket frame.
5. Planning rebuilds the target and socket collision pose from that pair.
6. Immediately before descent, a fresh pair is compared with the socket pose
   bound into the planned handoff. If the socket moved or relative alignment
   is no longer ready, correction and axial planning run again.
7. The planned axial path is executed in its existing planning-waypoint
   segments. After every stopped segment, a fresh socket pose is read.
8. If the socket moved beyond the existing translation/axis alignment tolerances, the
   robot reverses only the already visited axial path, repeats correction,
   replans against the new socket pose, and restarts descent.
9. If it did not move, the next segment continues. There is no newly imposed
   retry cap.
10. The existing stock force-stop behavior and final release/clear-view label
    remain separate and unchanged.

Socket movement and full socket-frame translation correction deliberately reuse
the legacy-named PRECISION_SAME_TRIAL_XY_TOLERANCE_MM and
PRECISION_SAME_TRIAL_AXIS_TOLERANCE_DEG. The same configured maximum step is applied to the norm of the full
three-dimensional correction, not independently to each component.  Mapping
`R_robot_socket [du, dv, dw]` to the robot frame means a tilted socket naturally
produces robot-frame X, Y, and Z motion. The online mode introduces no
additional arbitrary movement threshold.

## Capture4 deployment

The experiment-owned manager and MV-GoTrack checkout remain isolated under:

    /home/capture4/precision_insertion_mvgotrack

Deploy the branch manager/source through the existing script. It does not
modify shared capture services or environments:

    bash demo/precision-insertion/deploy_mvgotrack_capture4.sh \
      --source /path/to/MV-GoTrack \
      --checkpoint /path/to/gotrack_checkpoint.pt \
      --cam-param /path/to/capture4/cam_param

The online manager action is start-multi with objects.json; the runtime creates
that file with key and socket both scheduled every frame.

When the same CAD meshes are reused in the next trial, the manager invokes
MV-GoTrack's native per-object reinitialization for both poses instead of
reloading the model. A changed mesh restarts only this experiment-owned
tracker process.

## Static check and execution

    cd /home/hyunsu/precision-moving-socket

    PRECISION_EXPERIMENT_PROFILE=mvgotrack_moving_socket_capture4.env.sh \
      bash demo/precision-insertion/run_zerodex_capture4.sh --check

After the ordinary robot/camera commissioning is active:

    PRECISION_EXPERIMENT_PROFILE=mvgotrack_moving_socket_capture4.env.sh \
      bash demo/precision-insertion/run_zerodex_capture4.sh --run

Using the original profile, or setting the mode to fixed, restores the current
pipeline unchanged.

## Evidence

Online runs add:

- mvgotrack_multi/init_*/objects.json: both tracked CAD objects;
- mvgotrack_multi/mvgotrack_pose_stream.jsonl: v2 key/socket messages with
  shared frame IDs;
- same_trial_xy/pre_descent_recheck_*.json: current socket motion and
  relative key/socket readiness;
- stock insertion result moving_socket_cycles: per-segment socket motion,
  retreat, and replan history.
- socket_release_plan_replan_*: immutable release/extraction plans bound to
  the final handoff when the socket moved during descent.

## Validation boundary

The implementation is covered by offline parser, symmetry, same-frame
pairing, correction, planning-world, segmented-descent, retreat/replan,
release-binding, and fixed-mode regression tests. These tests do not claim a
physical moving-target insertion success. Before a live demonstration, deploy
the branch-owned capture4 manager, run --check, and first move the socket only
between correction cycles. Continuous slow motion can then be tested while
the segmented descent evidence records whether and where re-correction was
triggered.
