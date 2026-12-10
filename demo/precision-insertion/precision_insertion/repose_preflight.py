"""Compose unchanged Franka planning primitives for a held-key reset path.

This module plans only through the *still-grasped* release waypoint. It does
not open the hand, predict the drop, retreat, command motors, or label a reset
successful. The original AutoDex reset planner's empty-mesh lift scene is
not reused because that removes the fixed precision-insertion socket.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from autodex.utils.conversion import cart2se3
from autodex.utils.tabletop_geometry import table_surface_z

from .assets import AssetPaths
from .config import TaskMode
from .endpoint import _coal_mesh, _load_mesh
from .end_effector import (end_effector_spec, full_dof_end_effector_spec,
                           planner_end_effector_spec)
from .geometry import validate_se3
from .path_audit import (
    PathAuditLimits, _fixed_world_models, _held_pair_report,
)
from .preflight import _goal_met, _path
from .repose_path_audit import audit_repose_held_paths
from .table_surface import session_support_plane_robot
from .world import build_held_scene_from_trial, validated_frozen_socket_pose

UPRIGHT_REPOSE_CLEARANCE_M = 0.15


@dataclass(frozen=True)
class ReposeHeldPreflight:
    status: str
    lift_trajectory: np.ndarray | None
    transfer_trajectory: np.ndarray | None
    descent_trajectory: np.ndarray | None
    sampled_held_path_audit: dict | None
    planner_query_records: tuple[dict[str, Any], ...]
    T_robot_key_rest: np.ndarray
    release_height_m: float
    held_hand_q: np.ndarray
    held_hand_source: str

    def to_record(self) -> dict:
        spec = end_effector_spec()
        return {
            "schema": "precision_insertion_repose_held_preflight_v1",
            "status": self.status,
            "sampled_held_path_pass": (
                self.status == "sampled_held_path_pass_release_unplanned"),
            "planner_query_records": list(self.planner_query_records),
            "sample_counts": {
                name: None if path is None else len(path)
                for name, path in (
                    ("lift", self.lift_trajectory),
                    ("transfer", self.transfer_trajectory),
                    ("descent", self.descent_trajectory),
                )
            },
            "T_robot_key_rest": self.T_robot_key_rest.tolist(),
            "release_height_m": self.release_height_m,
            "held_hand_q": self.held_hand_q.tolist(),
            "held_hand_source": self.held_hand_source,
            "end_effector": spec.name,
            "sampled_held_path_audit": self.sampled_held_path_audit,
            "not_validated": [
                "observed post-squeeze key-in-hand pose and controller tracking",
                "measured start joint source, age and arm-hand timestamp alignment",
                "open-hand release, retreat and falling-key landing pose",
                "tabletop workspace/board-boundary coverage at release",
                "continuous swept geometry between sampled held-key poses",
                "physical reset or insertion success",
            ],
            "robot_ready": False,
        }


def build_v8_repose_rest_pose(
    *, shared_root: Path, mode: TaskMode, calibration,
    target_pose_stem: str, release_xy_robot_m: tuple[float, float],
    asset_support_tolerance_m: float,
) -> np.ndarray:
    """Place one genuine v8 tabletop pose at an explicitly chosen XY site.

    v8 tabletop transforms are expressed relative to a z=0 support plane.
    Preserve their exact orientation and local vertical offset, then add
    only the session's measured table height. The caller must independently
    select a location inside the usable board area and clear of the socket.
    """
    stem = str(target_pose_stem)
    if not stem.isdigit() or stem != f"{int(stem):03d}":
        raise ValueError("target pose stem must be a three-digit v8 ID")
    xy = np.asarray(release_xy_robot_m, dtype=np.float64)
    if xy.shape != (2,) or not np.all(np.isfinite(xy)):
        raise ValueError("release XY must be two finite robot-frame meters")
    tolerance = float(asset_support_tolerance_m)
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("asset support tolerance must be positive")
    assets = AssetPaths(Path(shared_root).expanduser().resolve(), mode)
    pose_path = assets.key_tabletop_dir / f"{stem}.npy"
    if not pose_path.is_file():
        raise FileNotFoundError(f"v8 tabletop pose missing: {pose_path}")
    rest = validate_se3(np.load(pose_path, allow_pickle=False),
                        name=f"v8 tabletop pose {stem}")
    mesh = _load_mesh(assets.raw_mesh(mode.key_object))
    local_bottom = float((mesh.vertices @ rest[:3, :3].T +
                          rest[:3, 3])[:, 2].min())
    if abs(local_bottom) > tolerance:
        raise ValueError("v8 tabletop asset does not rest on its z=0 plane")
    rest[:2, 3] = xy
    rest[2, 3] += float(table_surface_z(calibration.board))
    return rest


def validate_repose_rest_target(
    *, shared_root: Path, mode: TaskMode, calibration,
    T_robot_key_rest: np.ndarray, support_tolerance_m: float,
    minimum_rest_socket_clearance_m: float,
    minimum_board_edge_clearance_m: float,
) -> dict:
    """Fail closed on a floating/buried target or a key resting on socket.

    The caller still owns the choice of release site and post-release
    observation. The measured ChArUco corner hull is an optional placement
    region when a positive board margin is requested. It does not describe
    the physical tabletop boundary.
    """
    tolerance = float(support_tolerance_m)
    clearance = float(minimum_rest_socket_clearance_m)
    board_margin = float(minimum_board_edge_clearance_m)
    if (not math.isfinite(tolerance) or tolerance <= 0 or
            not math.isfinite(clearance) or clearance <= 0 or
            not math.isfinite(board_margin) or board_margin < 0):
        raise ValueError("support and socket limits must be positive; board margin may be zero")
    rest = validate_se3(T_robot_key_rest, name="reset target tabletop key")
    assets = AssetPaths(Path(shared_root).expanduser().resolve(), mode)
    key_mesh = _load_mesh(assets.raw_mesh(mode.key_object))
    if not key_mesh.is_watertight:
        raise ValueError("reset key CAD is not watertight")
    vertices = key_mesh.vertices @ rest[:3, :3].T + rest[:3, 3]
    min_z = float(vertices[:, 2].min())
    table_z = float(table_surface_z(calibration.board))
    try:
        support_normal, support_offset = session_support_plane_robot(calibration)
        minimum_support_distance = float(
            np.min(vertices @ support_normal) - support_offset)
    except ValueError:
        # Legacy ChArUco test fixtures may contain only a scalar table height.
        minimum_support_distance = min_z - table_z
    if abs(minimum_support_distance) > tolerance:
        raise ValueError("reset target key bottom does not match measured table")
    raw_corners = calibration.board.get("corners_robot_m")
    if board_margin > 0 and raw_corners is None and calibration.record.get(
            "scene_mode", "charuco_board") != "board_free":
        raise ValueError("measured ChArUco corners are needed for reset footprint")
    board_edge_distance = None
    if raw_corners is not None and board_margin > 0:
        corners = np.asarray(raw_corners, dtype=np.float64)
        if (corners.ndim != 2 or corners.shape[1] != 3 or len(corners) < 3 or
                not np.all(np.isfinite(corners))):
            raise ValueError("measured ChArUco corners are invalid")
        from scipy.spatial import ConvexHull, QhullError

        try:
            hull = ConvexHull(corners[:, :2])
        except QhullError as exc:
            raise ValueError("measured ChArUco footprint is degenerate") from exc
        signed = (vertices[:, :2] @ hull.equations[:, :2].T +
                  hull.equations[:, 2])
        board_edge_distance = float(np.min(-signed))
        if board_margin > 0 and board_edge_distance < board_margin:
            raise ValueError("reset key footprint exceeds measured ChArUco interior")
    fixed, _ = _fixed_world_models(
        calibration, mode=mode, shared_root=shared_root)
    socket_model, socket_pose, socket_mesh, occupancy = fixed["mesh/fixture_socket"]
    relative = np.linalg.inv(socket_pose) @ rest
    result = _held_pair_report(
        _coal_mesh(key_mesh), key_mesh, socket_model, socket_mesh,
        occupancy, relative)
    distance = float(result["minimum_surface_distance_m"])
    if result["colliding"] or distance < clearance:
        raise ValueError("reset target key collides with or approaches socket")
    return {"key_bottom_z_m": min_z, "table_surface_z_m": table_z,
            "minimum_support_plane_distance_m": minimum_support_distance,
            "minimum_board_edge_distance_m": board_edge_distance,
            "minimum_required_board_edge_clearance_m": board_margin,
            "key_socket_clearance_m": distance,
            "minimum_required_socket_clearance_m": clearance}


def _plan_held_return_to_table(
    *, planner, trial_scene: dict, shared_root: Path, calibration,
    mode: TaskMode, key_hand: np.ndarray, initial: np.ndarray,
    rest: np.ndarray, height: float, travel: float, held: np.ndarray,
    held_hand_source: str, limits: PathAuditLimits, lift: np.ndarray,
    queries: list[dict[str, Any]],
    preferred_transfer_goal_arm_q: np.ndarray | None = None,
) -> ReposeHeldPreflight:
    """Share the socket-aware held transfer/descent for reset and recovery."""
    carried_scene = build_held_scene_from_trial(
        trial_scene=trial_scene, calibration=calibration)

    def result(status: str, *, transfer=None, descent=None,
               audit=None) -> ReposeHeldPreflight:
        return ReposeHeldPreflight(
            status, lift, transfer, descent, audit, tuple(queries), rest.copy(),
            height, held.copy(), held_hand_source)

    release_key = rest.copy()
    release_key[2, 3] += height
    preplace_key = release_key.copy()
    preplace_key[2, 3] += travel
    release_wrist = release_key @ key_hand
    preplace_wrist = preplace_key @ key_hand
    preferred_transfer_goal = None
    if preferred_transfer_goal_arm_q is not None:
        spec = planner_end_effector_spec(planner)
        preferred_arm = np.asarray(
            preferred_transfer_goal_arm_q, dtype=np.float64)
        if (preferred_arm.shape != (spec.arm_dof,) or
                not np.all(np.isfinite(preferred_arm))):
            raise ValueError(
                f"preferred transfer goal must contain {spec.arm_dof} "
                "finite arm joints")
        preferred_transfer_goal = np.concatenate([preferred_arm, held])
    transfer_plan = planner.plan_cartesian_pose(
        lift[-1], preplace_wrist, scene_cfg=carried_scene,
        include_obj_obstacle=False, return_result=True, lock_hand=True,
        timing_phase="precision_insertion_repose_preflight",
        preferred_goal_full_qpos=preferred_transfer_goal)
    queries.append({
        "stage": "held_transfer", "planner_api": "plan_cartesian_pose",
        "success": bool(transfer_plan.success),
        "endpoint_seed_source": (
            "known_good_relocation_target_branch"
            if preferred_transfer_goal is not None else None),
        "constraint_mode": getattr(transfer_plan, "constraint_mode", None),
        "failure_stage": getattr(transfer_plan, "failure_stage", None),
    })
    if not transfer_plan.success or transfer_plan.trajectory is None:
        return result("held_transfer_unreachable")
    transfer = _path(transfer_plan.trajectory, "repose held transfer",
                     lift[-1], held)
    if not _goal_met(validate_se3(planner.fk_wrist(transfer[-1]),
                                  name="reset preplace FK"),
                     preplace_wrist, limits):
        return result("held_transfer_goal_residual", transfer=transfer)

    stroke = planner.plan_vertical_stroke(
        transfer[-1], preplace_wrist, release_wrist,
        expected_travel_m=travel, travel_tolerance_m=1e-5,
        scene_cfg=trial_scene, include_obj_obstacle=False,
        attached_object_pose_at_start=(
            validate_se3(planner.fk_wrist(transfer[-1]),
                         name="reset preplace actual FK") @
            np.linalg.inv(key_hand)),
        label="precision insertion repose held descent",
        timing_phase="precision_insertion_repose_preflight",
        return_result=True)
    queries.append({
        "stage": "held_descent", "planner_api": "plan_vertical_stroke",
        "success": bool(stroke.success),
        "failure_code": getattr(stroke, "failure_code", None),
        "failure_detail": getattr(stroke, "failure_detail", None),
        "failed_step": (
            None if stroke.success or not getattr(stroke, "step_records", None)
            else stroke.step_records[-1].get("step")),
        "failed_target_z_m": (
            None if stroke.success or not getattr(stroke, "step_records", None)
            else stroke.step_records[-1].get("target_z_m")),
    })
    if not stroke.success or stroke.trajectory is None:
        # A tabletop reorientation can make a straight world-Z descent
        # impossible even though the requested above-table release pose is
        # reachable through a collision-free free-space path.  This occurs
        # when an upright cylinder is rotated to a lying pose: one finger or
        # the wrist may cross the table on the vertical IK branch.  For a
        # positive drop height, try the exact same release pose directly.
        # cuRobo still checks the robot against the fixed world, and the
        # sampled held-object audit below still checks the full key and hand
        # against the socket and table before the path can pass.
        if height <= 0.0:
            return result("held_descent_unreachable", transfer=transfer)
        direct_plan = planner.plan_cartesian_pose(
            transfer[-1], release_wrist, scene_cfg=carried_scene,
            include_obj_obstacle=False, return_result=True, lock_hand=True,
            timing_phase="precision_insertion_repose_preflight")
        queries.append({
            "stage": "held_direct_release",
            "planner_api": "plan_cartesian_pose",
            "success": bool(direct_plan.success),
            "constraint_mode": getattr(direct_plan, "constraint_mode", None),
            "failure_stage": getattr(direct_plan, "failure_stage", None),
        })
        if not direct_plan.success or direct_plan.trajectory is None:
            return result("held_direct_release_unreachable", transfer=transfer)
        direct = _path(
            direct_plan.trajectory, "repose held direct release",
            transfer[-1], held)
        if not _goal_met(validate_se3(planner.fk_wrist(direct[-1]),
                                      name="reset direct-release FK"),
                         release_wrist, limits):
            return result("held_direct_release_goal_residual",
                          transfer=transfer, descent=direct)
        # Preserve the ordinary executor interface: the previously planned
        # transfer ends at pre-place and this general collision-checked path
        # is the descent/release segment.  Unlike the failed local Jacobian
        # continuation, its endpoint IK is seeded by that nearby pre-place
        # state and its joint-space path may move around the colliding branch.
        descent = direct
        audit = audit_repose_held_paths(
            shared_root=shared_root, mode=mode, calibration=calibration,
            planner=planner, lift_trajectory=lift,
            transfer_trajectory=transfer, descent_trajectory=descent,
            held_hand_q=held, T_key_hand=key_hand,
            T_robot_key_initial=initial, T_robot_key_rest=rest,
            release_height_m=height, limits=limits)
        if not audit["sampled_clear"]:
            return result("sampled_held_path_rejected", transfer=transfer,
                          descent=descent, audit=audit)
        return result("sampled_held_path_pass_release_unplanned",
                      transfer=transfer, descent=descent, audit=audit)
    descent = _path(stroke.trajectory, "repose held descent",
                    transfer[-1], held)
    if not _goal_met(validate_se3(planner.fk_wrist(descent[-1]),
                                  name="reset release FK"),
                     release_wrist, limits):
        return result("held_descent_goal_residual", transfer=transfer,
                      descent=descent)

    audit = audit_repose_held_paths(
        shared_root=shared_root, mode=mode, calibration=calibration,
        planner=planner, lift_trajectory=lift,
        transfer_trajectory=transfer, descent_trajectory=descent,
        held_hand_q=held, T_key_hand=key_hand,
        T_robot_key_initial=initial, T_robot_key_rest=rest,
        release_height_m=height, limits=limits)
    if not audit["sampled_clear"]:
        return result("sampled_held_path_rejected", transfer=transfer,
                      descent=descent, audit=audit)
    return result("sampled_held_path_pass_release_unplanned",
                  transfer=transfer, descent=descent, audit=audit)


def plan_repose_held_from_state(
    *, planner, trial_scene: dict, shared_root: Path, calibration,
    mode: TaskMode, T_key_hand: np.ndarray, measured_start_q: np.ndarray,
    T_robot_key_rest: np.ndarray, release_height_m: float,
    minimum_rest_socket_clearance_m: float,
    minimum_board_edge_clearance_m: float, limits: PathAuditLimits,
    preplace_vertical_travel_m: float = 0.10,
    preferred_transfer_goal_arm_q: np.ndarray | None = None,
) -> ReposeHeldPreflight:
    """Plan a failed trial's held-key return after an external withdrawal.

    The start is a *measured* held state already clear of the socket. The
    caller must separately bind that state to a completed withdrawal and
    establish the post-squeeze key/hand relation. The two identical first
    rows are an audit-only hold, not a second lift or an executable path.
    """
    limits.validate()
    spec = planner_end_effector_spec(planner)
    start = np.asarray(measured_start_q, dtype=np.float64)
    if start.shape != (spec.full_dof,) or not np.all(np.isfinite(start)):
        raise ValueError(
            f"held return needs a measured finite {spec.full_dof}-DOF state")
    height = float(release_height_m)
    travel = float(preplace_vertical_travel_m)
    if (not math.isfinite(height) or height < 0 or
            not math.isfinite(travel) or travel <= 0):
        raise ValueError("held return height must be nonnegative and travel positive")
    root = Path(shared_root).expanduser().resolve()
    validated_frozen_socket_pose(mode=mode, shared_root=root,
                                 calibration=calibration)
    rest = validate_se3(T_robot_key_rest, name="failed-trial tabletop target")
    validate_repose_rest_target(
        shared_root=root, mode=mode, calibration=calibration,
        T_robot_key_rest=rest,
        support_tolerance_m=limits.goal_position_tolerance_m,
        minimum_rest_socket_clearance_m=minimum_rest_socket_clearance_m,
        minimum_board_edge_clearance_m=minimum_board_edge_clearance_m)
    key_hand = validate_se3(T_key_hand, name="failed-trial T_key_hand")
    initial = validate_se3(
        validate_se3(planner.fk_wrist(start), name="measured held wrist") @
        np.linalg.inv(key_hand), name="inferred held key start")
    hold = np.repeat(start[None, :], 2, axis=0)
    return _plan_held_return_to_table(
        planner=planner, trial_scene=trial_scene, shared_root=root,
        calibration=calibration, mode=mode, key_hand=key_hand,
        initial=initial, rest=rest, height=height, travel=travel,
        held=start[spec.arm_dof:].copy(), held_hand_source="measured", limits=limits,
        lift=hold, queries=[{
            "stage": "measured_held_start", "success": True,
            "planner_api": "measured_state_no_lift",
            "executable_lift": False,
        }], preferred_transfer_goal_arm_q=preferred_transfer_goal_arm_q)


def plan_repose_held_chain(
    *, planner, pickup_plan, trial_scene: dict, shared_root: Path,
    calibration, mode: TaskMode, T_key_hand: np.ndarray,
    T_robot_key_rest: np.ndarray, release_height_m: float,
    minimum_rest_socket_clearance_m: float,
    minimum_board_edge_clearance_m: float,
    held_hand_q: np.ndarray, held_hand_source: str,
    limits: PathAuditLimits, lift_height_m: float = 0.10,
    preplace_vertical_travel_m: float = 0.10,
    measured_start_q: np.ndarray | None = None,
    preferred_transfer_goal_arm_q: np.ndarray | None = None,
) -> ReposeHeldPreflight:
    """Plan pickup-end → held lift → high transfer → straight-down release.

    ``pickup_plan`` is the unchanged AutoDex v8 planner result for one exact
    reset seed and the fresh key scene. In ``measured`` mode the *whole* 13-DoF
    post-squeeze state is required; only changing the finger joints of the
    nominal pickup endpoint would not represent the robot's actual start.
    The selected key-to-hand transform is still a hypothesis that requires
    independent physical calibration and a future-trial surface bound before
    any real transfer. This planner-only result never grants motor permission.
    """
    limits.validate()
    spec = planner_end_effector_spec(planner)
    if held_hand_source not in {"measured", "commanded_nominal"}:
        raise ValueError("held hand source must be measured or commanded_nominal")
    held = np.asarray(held_hand_q, dtype=np.float64)
    if held.shape != (spec.hand_dof,) or not np.all(np.isfinite(held)):
        raise ValueError(
            f"held_hand_q must contain {spec.hand_dof} finite {spec.name} joints")
    height = float(release_height_m)
    travel = float(preplace_vertical_travel_m)
    lift_h = float(lift_height_m)
    if (not math.isfinite(height) or height < 0 or
            not math.isfinite(travel) or travel <= 0 or
            not math.isfinite(lift_h) or lift_h <= 0):
        raise ValueError("lift/travel must be positive and release height nonnegative")
    key_hand = validate_se3(T_key_hand, name="reset T_key_hand")
    rest = validate_se3(T_robot_key_rest, name="reset tabletop key target")
    root = Path(shared_root).expanduser().resolve()
    validated_frozen_socket_pose(mode=mode, shared_root=root,
                                 calibration=calibration)
    target = trial_scene["mesh"]["target"]
    initial = validate_se3(cart2se3(np.asarray(target["pose"], dtype=float)),
                           name="fresh reset T_robot_key")
    validate_repose_rest_target(
        shared_root=root, mode=mode, calibration=calibration,
        T_robot_key_rest=rest,
        support_tolerance_m=limits.goal_position_tolerance_m,
        minimum_rest_socket_clearance_m=minimum_rest_socket_clearance_m,
        minimum_board_edge_clearance_m=minimum_board_edge_clearance_m)
    if (not pickup_plan.success or pickup_plan.lift_preflight is None or
            pickup_plan.traj is None):
        raise ValueError("AutoDex reset pickup did not pass approach/lift preflight")
    pickup = np.asarray(pickup_plan.traj, dtype=np.float64)
    if (pickup.ndim != 2 or pickup.shape[1] != spec.full_dof or len(pickup) < 2 or
            not np.all(np.isfinite(pickup))):
        raise ValueError(
            f"reset pickup has no valid {spec.full_dof}-DOF path")
    requested_wrist = validate_se3(pickup_plan.wrist_se3,
                                   name="selected reset pickup wrist")
    if not _goal_met(requested_wrist, initial @ key_hand, limits):
        raise ValueError("reset pickup wrist differs from fresh key/seed")
    if held_hand_source == "measured":
        if measured_start_q is None:
            raise ValueError("measured repose needs a full post-squeeze start")
        lift_start = np.asarray(measured_start_q, dtype=np.float64)
        if (lift_start.shape != (spec.full_dof,) or
                not np.all(np.isfinite(lift_start)) or
                not np.allclose(lift_start[spec.arm_dof:], held, atol=1e-8, rtol=0)):
            label = ("Inspire" if spec.name == "inspire"
                     else "Franka gripper")
            raise ValueError(f"measured repose start differs from held {label}")
        lift_start = lift_start.copy()
    else:
        if measured_start_q is not None:
            raise ValueError("nominal repose cannot consume a measured start")
        lift_start = pickup[-1].copy()
        lift_start[spec.arm_dof:] = held
    if not _goal_met(validate_se3(planner.fk_wrist(lift_start),
                                  name="reset post-grasp FK"),
                     requested_wrist, limits):
        raise ValueError("reset post-grasp FK differs from selected wrist")

    queries: list[dict[str, Any]] = []

    def result(status: str, *, lift=None, transfer=None, descent=None,
               audit=None) -> ReposeHeldPreflight:
        return ReposeHeldPreflight(
            status, lift, transfer, descent, audit, tuple(queries), rest.copy(),
            height, held.copy(), held_hand_source)

    lift_plan = planner.plan_lift_preflight(
        lift_start, trial_scene, lift_h=lift_h)
    queries.append({"stage": "held_lift", "planner_api": "plan_lift_preflight",
                    "success": lift_plan is not None})
    if lift_plan is None:
        return result("held_lift_unreachable")
    lift = _path(lift_plan.traj, "repose held lift", lift_start, held)
    expected_lift = requested_wrist.copy()
    expected_lift[2, 3] += lift_h
    if not _goal_met(validate_se3(planner.fk_wrist(lift[-1]),
                                  name="reset lift FK"), expected_lift, limits):
        return result("held_lift_goal_residual", lift=lift)

    return _plan_held_return_to_table(
        planner=planner, trial_scene=trial_scene, shared_root=root,
        calibration=calibration, mode=mode, key_hand=key_hand,
        initial=initial, rest=rest, height=height, travel=travel,
        held=held, held_hand_source=held_hand_source, limits=limits,
        lift=lift, queries=queries,
        preferred_transfer_goal_arm_q=preferred_transfer_goal_arm_q)
