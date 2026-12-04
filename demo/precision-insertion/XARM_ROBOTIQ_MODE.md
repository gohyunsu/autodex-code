# xArm6 + Robotiq 2F-85 mode

This mode runs the precision-insertion task arm on the ZeroDex bimanual
xArm6 + Robotiq 2F-85 while leaving the Franka + Inspire path available.

## Scope

The implementation includes the xArm state/command adapter, Robotiq remote
adapter, cuRobo robot model, dynamic six/seven arm-DoF handling, clear-view
pose, pickup/transfer/insertion/recovery paths, and the latest xArm hand-eye
calibration binding. Development and verification did not command a camera,
arm, or gripper.

The xArm/Robotiq fixed mount is represented by the identity link6-to-gripper
transform recorded in the current bimanual configuration. If the physical
adapter changes, update that transform and regenerate the robot assets before
motion.

## Profiles

Use the xArm machine profile:

```bash
export PRECISION_SYSTEM_PROFILE=$PWD/demo/precision-insertion/config/zerodex_xarm_robotiq.env.sh
export PRECISION_GAP_MM=3
```

Add continuous key/socket MV-GoTrack only when the moving-socket experiment is
wanted:

```bash
export PRECISION_EXPERIMENT_PROFILE=mvgotrack_moving_socket_capture4.env.sh
```

The system profile selects:

- xArm6 at `192.168.1.196`
- Robotiq 2F-85 through the existing capture4 remote adapter
- the xArm-specific cuRobo URDF/config/sphere model
- the 2026-12-04 xArm hand-eye calibration
- the four capture4 cameras covered by that calibration
- unconstrained AutoDex-style multi-view key and socket pose estimation

The table plane remains in the collision/support scene. It does not force the
socket center or axis in the default `ignore_sil_loss` perception mode.

## Target construction

The measured or tracked socket pose is `T_robot_socket`. CAD task geometry
stores `T_socket_key_preinsert`, `T_socket_key_entry`, and the insertion
direction. The key and wrist goals are composed as

```text
T_robot_key_preinsert  = T_robot_socket * T_socket_key_preinsert
T_robot_hand_preinsert = T_robot_key_preinsert * T_key_hand
```

Socket-frame translation and key-axis orientation residuals are estimated
separately. The correction planner composes both into one six-dimensional
wrist goal. Cylinder yaw is a symmetry gauge and is not treated as an
observable orientation error.

In online moving-socket mode, same-frame MV-GoTrack key/socket publications
are paired. The current socket center and signed opening axis replace the
initial socket transform whenever targets are rebuilt. During segmented
descent, confirmed motion beyond the existing task alignment tolerances causes
retreat, re-correction, and replanning from the latest socket pose.

## Offline checks

Generate deterministic robot assets:

```bash
python scripts/precision_insertion/build_xarm_robotiq_assets.py
```

Run the static profile audit without camera, CUDA model load, or robot access:

```bash
PRECISION_SYSTEM_PROFILE=$PWD/demo/precision-insertion/config/zerodex_xarm_robotiq.env.sh \
PRECISION_EXPERIMENT_PROFILE=mvgotrack_moving_socket_capture4.env.sh \
PRECISION_GAP_MM=3 \
bash demo/precision-insertion/run_zerodex_capture4.sh --check
```

Run the regression suite:

```bash
PYTHONPATH=demo/precision-insertion:. \
python -m pytest -q demo/precision-insertion/tests
```

The first live launch should use the same two profiles, but it is intentionally
not part of this no-motion integration task.
