"""Compose unchanged AutoDex planning primitives into an insertion preflight.

The caller has already selected one v8 grasp and obtained AutoDex's pickup
``PlanResult`` for the fresh key scene. This module does *no* robot I/O. It
replans the lift at the selected held end-effector pose, plans transfer and a
continuous socket-axis Jacobian stroke, and audits the held
key/hand along those dense trajectories. There is no guarded contact control,
between-sample swept proof, release or physical success claim.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from autodex.utils.conversion import cart2se3

from .assets import AssetPaths
from .axis_jacobian import plan_jacobian_axis_stroke
from .end_effector import planner_end_effector_spec
from .world import build_held_scene_from_trial
from .geometry import pose_angle_deg, validate_se3
from .path_audit import PathAuditLimits, audit_held_joint_paths
from .targets import InsertionTargets
from .timing_profile import timed


@dataclass(frozen=True)
class InsertionPreflight:
    status: str
    lift_trajectory: np.ndarray | None
    transfer_trajectory: np.ndarray | None
    axial_trajectory: np.ndarray | None
    sampled_held_path_audit: dict[str, Any] | None
    axial_waypoint_count: int
    held_hand_q: np.ndarray
    held_hand_source: str
    planner_query_records: tuple[dict[str, Any], ...]

    @property
    def sampled_planning_pass(self) -> bool:
        return self.status == "sampled_planning_pass"

    def to_record(self) -> dict[str, Any]:
        return {
            "schema": "precision_insertion_planning_preflight_v1",
            "status": self.status,
            "sampled_planning_pass": self.sampled_planning_pass,
            "axial_waypoint_count": self.axial_waypoint_count,
            "held_hand_q": self.held_hand_q.tolist(),
            "held_hand_source": self.held_hand_source,
            "planner_query_records": list(self.planner_query_records),
            "sample_counts": {
                name: None if path is None else int(len(path))
                for name, path in (
                    ("lift", self.lift_trajectory),
                    ("transfer", self.transfer_trajectory),
                    ("axial", self.axial_trajectory),
                )
            },
            "sampled_held_path_audit": self.sampled_held_path_audit,
            "not_validated": [
                "measured end-effector joint state or grasp rigidity after pickup",
                "initial key/table support contact during squeeze",
                "executor replay contract for this separately replanned held lift",
                "continuous swept geometry between FK samples",
                "guarded force/contact insertion and physical task success",
            ],
            "robot_ready": False,
        }


def _path(value: Any, name: str, start_q: np.ndarray,
          held_q: np.ndarray) -> np.ndarray:
    full_dof = len(start_q)
    arm_dof = full_dof - len(held_q)
    path = np.asarray(value, dtype=np.float64)
    if path.ndim != 2 or path.shape[1] != full_dof or len(path) < 2:
        raise ValueError(
            f"{name} must be a nonempty dense {full_dof}-DOF path")
    if not np.all(np.isfinite(path)):
        raise ValueError(f"{name} contains non-finite joints")
    if not np.allclose(path[0], start_q, atol=1e-4, rtol=0):
        delta = float(np.max(np.abs(path[0] - start_q)))
        raise ValueError(
            f"{name} does not start at the previous joint state "
            f"(max_abs_delta_rad={delta:.6g})")
    # AutoDex's Cartesian planner optimizes all configured joints, even when
    # the requested start and goal have identical fingers. Its interpolated
    # path can therefore contain small finger motion. Execute the optimized
    # arm path with the selected held hand pose instead; the downstream
    # full-key/hand audit evaluates this exact path before it can be used.
    path = path.copy()
    path[:, arm_dof:] = held_q
    return path


def _key_axial_length_m(shared_root: Path, targets: InsertionTargets) -> float:
    """Read the CAD key length used to lift transfer staging above the socket."""
    geometry = json.loads(AssetPaths(
        Path(shared_root).expanduser().resolve(), targets.mode,
    ).task_geometry.read_text(encoding="utf-8"))
    frame = geometry.get("key_frame") if isinstance(geometry, dict) else None
    if not isinstance(frame, dict):
        raise ValueError("task geometry lacks the key axial frame")
    rear = float(frame.get("grasp_rear_z_m", float("nan")))
    tip = float(frame.get("tip_z_m", float("nan")))
    length = abs(tip - rear)
    if not math.isfinite(length) or not 0.01 <= length <= 0.5:
        raise ValueError("task geometry has an invalid key axial length")
    return length


def _planner_end_effector(planner):
    return planner_end_effector_spec(planner)


def _goal_met(actual: np.ndarray, expected: np.ndarray,
              limits: PathAuditLimits) -> bool:
    return (np.linalg.norm(actual[:3, 3] - expected[:3, 3]) <=
            limits.goal_position_tolerance_m and
            pose_angle_deg(actual, expected) <=
            limits.goal_rotation_tolerance_deg)


def plan_insertion_after_pickup(
    *, planner, pickup_plan, trial_scene: dict,
    shared_root: Path, calibration, targets: InsertionTargets,
    pickup_T_key_hand: np.ndarray | None = None,
    held_hand_q: np.ndarray, held_hand_source: str,
    limits: PathAuditLimits, axial_waypoint_step_m: float,
    exact_distances: bool = True,
) -> InsertionPreflight:
    """Attempt one grasp's nominal lift, transfer and 20 mm axial preflight.

    ``pickup_plan`` must be the unchanged AutoDex planner's successful
    approach/lift result for this exact fresh key scene and a *single* already
    endpoint-screened v8 candidate. ``held_hand_q`` is the hand configuration
    modeled throughout lift and transfer; label its provenance truthfully.
    Supplying ``commanded_nominal`` never proves the physical grip.
    ``exact_distances=False`` keeps the sampled collision decision but skips
    the diagnostic per-pair minimum-distance scan for candidate selection.

    A failed cuRobo query returns a stage-specific status. CUDA/solver faults,
    stale assets or contradictory frames raise: they must not be converted
    into ordinary infeasibility or a fallback robot motion.
    """
    limits.validate()
    step = float(axial_waypoint_step_m)
    if not math.isfinite(step) or not 0 < step <= 0.005:
        raise ValueError("axial waypoint step must be finite and <= 5 mm")
    spec = _planner_end_effector(planner)
    held = np.asarray(held_hand_q, dtype=np.float64)
    if held.shape != (spec.hand_dof,) or not np.all(np.isfinite(held)):
        raise ValueError(
            f"held_hand_q must contain {spec.hand_dof} finite {spec.name} joints")
    if held_hand_source not in {"measured", "commanded_nominal"}:
        raise ValueError("held_hand_source must be measured or commanded_nominal")
    if not isinstance(trial_scene, dict) or not isinstance(
            trial_scene.get("mesh"), dict):
        raise ValueError("trial scene is missing the key/socket collision meshes")
    target_mesh = trial_scene["mesh"].get("target")
    if not isinstance(target_mesh, dict):
        raise ValueError("fresh trial key target is missing")
    frozen = calibration.collision_scene
    if (trial_scene.get("cuboid") != frozen.get("cuboid") or
            {name: value for name, value in trial_scene["mesh"].items()
             if name != "target"} != frozen.get("mesh")):
        raise ValueError("trial scene differs from frozen socket/table world")

    key_pose = validate_se3(cart2se3(np.asarray(target_mesh["pose"], dtype=float)),
                            name="fresh T_robot_key")
    if not pickup_plan.success or pickup_plan.lift_preflight is None:
        raise ValueError("AutoDex pickup did not pass approach and lift preflight")
    # A learned socket-XY command correction changes only the insertion
    # wrist target.  Pickup was planned with the catalog grasp relation and
    # must be checked against that original relation, not against the later
    # insertion correction.
    pickup_relation = (targets.T_key_hand if pickup_T_key_hand is None
                       else validate_se3(
                           pickup_T_key_hand,
                           name="pickup catalog T_key_hand"))
    expected_wrist = key_pose @ pickup_relation
    requested_wrist = validate_se3(pickup_plan.wrist_se3,
                                   name="selected pickup wrist")
    if not _goal_met(requested_wrist, expected_wrist, limits):
        raise ValueError("pickup wrist does not match fixed key/hand grasp")
    pickup = np.asarray(pickup_plan.traj, dtype=np.float64)
    if (pickup.ndim != 2 or pickup.shape[1] != spec.full_dof or len(pickup) < 2 or
            not np.all(np.isfinite(pickup))):
        raise ValueError(
            f"AutoDex pickup has no valid {spec.full_dof}-DOF trajectory")

    # Original plan() models the grasp-pose hand for its lift, but the
    # executor may continue squeezing after grasp. Replan from the same arm
    # endpoint with the explicitly selected held hand state; never silently
    # reuse a lift checked with different finger geometry.
    lift_start = pickup[-1].copy()
    lift_start[spec.arm_dof:] = held
    if not _goal_met(validate_se3(planner.fk_wrist(lift_start),
                                  name="post-grasp FK"), requested_wrist, limits):
        raise ValueError("post-grasp FK disagrees with the selected wrist")

    query_records: list[dict[str, Any]] = []

    def result(status: str, *, lift=None, transfer=None, axial=None,
               audit=None, waypoints=0) -> InsertionPreflight:
        return InsertionPreflight(status, lift, transfer, axial, audit,
                                  waypoints, held.copy(), held_hand_source,
                                  tuple(query_records))

    with timed("planning.held_lift", phase="planning", kind="planning"):
        lift_plan = planner.plan_lift_preflight(
            lift_start, trial_scene, lift_h=0.10)
    query_records.append({"stage": "held_lift", "success": lift_plan is not None,
                          "planner_api": "plan_lift_preflight"})
    if lift_plan is None:
        return result("held_lift_unreachable")
    lift = _path(lift_plan.traj, "held lift", lift_start, held)
    lift_goal = validate_se3(planner.fk_wrist(lift[-1]), name="lift endpoint FK")
    expected_lift = requested_wrist.copy()
    expected_lift[2, 3] += 0.10
    if not _goal_met(lift_goal, expected_lift, limits):
        raise ValueError("held lift does not reach AutoDex's 10 cm lift target")

    return plan_held_transfer_and_axial(
        planner=planner, trial_scene=trial_scene, shared_root=shared_root,
        calibration=calibration, targets=targets, start_q=lift[-1],
        held_hand_q=held, held_hand_source=held_hand_source, limits=limits,
        axial_waypoint_step_m=step, lift_trajectory=lift,
        prior_query_records=tuple(query_records),
        exact_distances=exact_distances)


def plan_held_transfer_and_axial(
    *, planner, trial_scene: dict, shared_root: Path, calibration,
    targets: InsertionTargets, start_q: np.ndarray,
    held_hand_q: np.ndarray, held_hand_source: str,
    limits: PathAuditLimits, axial_waypoint_step_m: float,
    lift_trajectory: np.ndarray | None = None,
    prior_query_records: tuple[dict[str, Any], ...] = (),
    start_at_preinsert: bool = False,
    exact_distances: bool = True,
    preferred_transfer_goal_q: np.ndarray | None = None,
    socket_pose_robot: np.ndarray | None = None,
    observed_held_target: bool = False,
) -> InsertionPreflight:
    """Plan from a measured held state to preinsert and nominal 20 mm pose.

    Initial trials call this after the held lift; bounded XY retries call it
    after confirmed axial withdrawal. With ``start_at_preinsert=True``, a
    measured post-transfer hold must already meet the freshly reconstructed
    hand target: no second transfer is planned, and the two identical rows in
    the transfer audit are a stationary hold, not an executable trajectory.
    All variants reuse the same axial Jacobian continuation and full-key/whole-hand
    sampled audit. This never executes contact motion.
    """
    limits.validate()
    step = float(axial_waypoint_step_m)
    if not math.isfinite(step) or not 0 < step <= 0.005:
        raise ValueError("axial waypoint step must be finite and <= 5 mm")
    spec = _planner_end_effector(planner)
    held = np.asarray(held_hand_q, dtype=np.float64)
    if held.shape != (spec.hand_dof,) or not np.all(np.isfinite(held)):
        raise ValueError(
            f"held_hand_q must contain {spec.hand_dof} finite {spec.name} joints")
    if held_hand_source not in {"measured", "commanded_nominal"}:
        raise ValueError("held_hand_source must be measured or commanded_nominal")
    frozen = calibration.collision_scene
    if (not isinstance(trial_scene, dict) or
            trial_scene.get("cuboid") != frozen.get("cuboid") or
            not isinstance(trial_scene.get("mesh"), dict) or
            {name: value for name, value in trial_scene["mesh"].items()
             if name != "target"} != frozen.get("mesh")):
        raise ValueError("trial scene differs from frozen socket/table world")
    planning_scene = (trial_scene if socket_pose_robot is None else
                      build_held_scene_from_trial(
                          trial_scene=trial_scene, calibration=calibration,
                          socket_pose_robot=socket_pose_robot))
    start = np.asarray(start_q, dtype=np.float64)
    if (start.shape != (spec.full_dof,) or not np.all(np.isfinite(start)) or
            not np.allclose(start[spec.arm_dof:], held, atol=1e-4, rtol=0)):
        raise ValueError(
            f"held transfer start must be finite {spec.full_dof}-DOF with fixed hand")
    if lift_trajectory is not None:
        lift = np.asarray(lift_trajectory, dtype=np.float64)
        if not np.allclose(lift[-1], start, atol=1e-4, rtol=0):
            raise ValueError("held lift does not end at transfer start")
    else:
        lift = None
    query_records: list[dict[str, Any]] = list(prior_query_records)

    def result(status: str, *, transfer=None, axial=None,
               audit=None, waypoints=0) -> InsertionPreflight:
        return InsertionPreflight(
            status, lift, transfer, axial, audit, waypoints, held.copy(),
            held_hand_source, tuple(query_records))

    if start_at_preinsert:
        if not _goal_met(validate_se3(planner.fk_wrist(start),
                                      name="measured arrival wrist FK"),
                         targets.T_robot_hand_preinsert, limits):
            return result("arrival_hold_goal_residual")
        transfer = np.repeat(start[None, :], 2, axis=0)
        query_records.append({
            "stage": "arrival_hold", "success": True,
            "planner_api": "measured_fk_no_transfer",
            "executable_transfer": False,
        })
    else:
        preferred_goal = None
        if preferred_transfer_goal_q is not None:
            preferred_goal = np.asarray(
                preferred_transfer_goal_q, dtype=np.float64)
            if (preferred_goal.shape != (spec.full_dof,) or
                    not np.all(np.isfinite(preferred_goal)) or
                    not np.allclose(preferred_goal[spec.arm_dof:], held,
                                    atol=1e-4, rtol=0)):
                raise ValueError(
                    "preferred transfer endpoint must preserve the measured hold")
        transfer_kwargs = {
            "scene_cfg": planning_scene,
            "include_obj_obstacle": False,
            "return_result": True,
            "lock_hand": True,
            "timing_phase": "precision_insertion_preflight",
        }
        if preferred_goal is not None:
            transfer_kwargs["preferred_goal_full_qpos"] = preferred_goal
        with timed("planning.held_transfer", phase="planning", kind="planning"):
            transfer_result = planner.plan_cartesian_pose(
                start, targets.T_robot_hand_preinsert, **transfer_kwargs)
        query_records.append({
            "stage": "transfer", "success": bool(transfer_result.success),
            "planner_api": "plan_cartesian_pose",
            "constraint_mode": getattr(transfer_result, "constraint_mode", None),
            "failure_stage": getattr(transfer_result, "failure_stage", None),
            "planner_timing": dict(getattr(transfer_result, "timing", {}) or {}),
            "hand_lock": dict(getattr(transfer_result, "hand_lock", {}) or {}),
            "endpoint_seed_source": (
                None if preferred_goal is None else
                "initial_sampled_axial_feasible_transfer_endpoint"),
        })
        if not transfer_result.success or transfer_result.trajectory is None:
            return result("transfer_unreachable")
        transfer = _path(transfer_result.trajectory, "held transfer", start, held)
        if not _goal_met(validate_se3(planner.fk_wrist(transfer[-1]),
                                      name="transfer endpoint FK"),
                         targets.T_robot_hand_preinsert, limits):
            return result("transfer_goal_residual", transfer=transfer)

    travel = targets.preinsert_clearance_m + targets.target_depth_m
    count = int(math.ceil(travel / step))
    if count < 1:
        raise ValueError("insertion travel is invalid")
    with timed("planning.axial_jacobian", phase="planning", kind="planning",
               waypoint_count=count):
        query = plan_jacobian_axis_stroke(
            planner, transfer[-1], targets.T_robot_hand_preinsert,
            targets.T_robot_hand_verification,
            axis_robot=targets.insertion_axis_robot, scene_cfg=planning_scene,
            expected_travel_m=travel, step_m=step)
    query_records.extend({
        **row, "planner_api": "plan_jacobian_axis_stroke",
    } for row in query.step_records)
    if not query.success or query.trajectory is None:
        if query.step_records:
            query_records[-1].update({
                "stroke_failure_code": getattr(query, "failure_code", None),
                "stroke_failure_detail": getattr(query, "failure_detail", None),
            })
        completed = sum(row["success"] is True for row in query.step_records)
        return result("axial_waypoint_unreachable", transfer=transfer,
                      waypoints=completed)
    axial = _path(query.trajectory, "socket-axis Jacobian stroke",
                  transfer[-1], held)
    if not _goal_met(validate_se3(planner.fk_wrist(axial[-1]),
                                  name="axial endpoint FK"),
                     targets.T_robot_hand_verification, limits):
        return result("axial_waypoint_goal_residual", transfer=transfer,
                      waypoints=count)
    query_records[-1]["execution_validation"] = query.validation
    with timed("planning.held_path_audit", phase="planning", kind="geometry",
               sample_count=sum(len(path) for path in (transfer, axial)
                                if path is not None) +
               (0 if lift is None else len(lift))):
        sampled = audit_held_joint_paths(
            shared_root=shared_root, calibration=calibration, targets=targets,
            planner=planner, transfer_trajectory=transfer,
            descent_trajectory=axial, held_hand_q=held, limits=limits,
            lift_trajectory=lift, stop_on_first_geometry_failure=True,
            exact_distances=exact_distances,
            socket_pose_robot=socket_pose_robot,
            observed_held_target=observed_held_target)
    if not sampled["sampled_clear"]:
        failures = sampled.get("failures")
        transfer_hit_socket = (
            not start_at_preinsert and isinstance(failures, list) and
            any(isinstance(row, dict) and row.get("stage") == "transfer" and
                row.get("moving") == "key" and
                row.get("obstacle") == "mesh/fixture_socket"
                for row in failures))
        if transfer_hit_socket:
            # A collision-free arm-only MotionGen path can still swing the
            # separately modelled held key through the socket.  Replan through
            # one CAD-derived point above the socket, then approach the saved
            # pre-insertion pose exactly along the measured socket axis.
            staging_height = max(
                _key_axial_length_m(shared_root, targets), travel)
            staging_pose = targets.T_robot_hand_preinsert.copy()
            staging_pose[:3, 3] -= (
                staging_height * targets.insertion_axis_robot)
            staging_result = planner.plan_cartesian_pose(
                start, staging_pose, **transfer_kwargs)
            query_records.append({
                "stage": "transfer_staging",
                "success": bool(staging_result.success),
                "planner_api": "plan_cartesian_pose",
                "constraint_mode": getattr(
                    staging_result, "constraint_mode", None),
                "failure_stage": getattr(staging_result, "failure_stage", None),
                "planner_timing": dict(
                    getattr(staging_result, "timing", {}) or {}),
                "hand_lock": dict(
                    getattr(staging_result, "hand_lock", {}) or {}),
                "staging_height_m": staging_height,
                "source": "cad_key_axial_length",
            })
            if staging_result.success and staging_result.trajectory is not None:
                staging = _path(
                    staging_result.trajectory, "held transfer staging",
                    start, held)
                if _goal_met(validate_se3(
                        planner.fk_wrist(staging[-1]),
                        name="transfer staging endpoint FK"),
                        staging_pose, limits):
                    staged_descent = plan_jacobian_axis_stroke(
                        planner, staging[-1], staging_pose,
                        targets.T_robot_hand_preinsert,
                        axis_robot=targets.insertion_axis_robot,
                        scene_cfg=planning_scene,
                        expected_travel_m=staging_height,
                        step_m=step)
                    query_records.extend({
                        **row,
                        "stage": "transfer_axis_waypoint",
                        "planner_api": "plan_jacobian_axis_stroke",
                        "source": "cad_key_axial_staging",
                    } for row in staged_descent.step_records)
                    if (staged_descent.success and
                            staged_descent.trajectory is not None):
                        descent = _path(
                            staged_descent.trajectory,
                            "staged socket-axis transfer",
                            staging[-1], held)
                        staged_transfer = np.concatenate(
                            [staging, descent[1:]], axis=0)
                        staged_axial = plan_jacobian_axis_stroke(
                            planner, staged_transfer[-1],
                            targets.T_robot_hand_preinsert,
                            targets.T_robot_hand_verification,
                            axis_robot=targets.insertion_axis_robot,
                            scene_cfg=planning_scene,
                            expected_travel_m=travel, step_m=step)
                        query_records.extend({
                            **row,
                            "planner_api": "plan_jacobian_axis_stroke",
                            "source": "post_staging_insertion",
                        } for row in staged_axial.step_records)
                        if (staged_axial.success and
                                staged_axial.trajectory is not None):
                            staged_axial_path = _path(
                                staged_axial.trajectory,
                                "post-staging socket-axis stroke",
                                staged_transfer[-1], held)
                            with timed(
                                    "planning.held_path_audit_staged",
                                    phase="planning", kind="geometry",
                                    sample_count=(len(staged_transfer) +
                                                  len(staged_axial_path))):
                                staged_sampled = audit_held_joint_paths(
                                    shared_root=shared_root,
                                    calibration=calibration,
                                    targets=targets, planner=planner,
                                    transfer_trajectory=staged_transfer,
                                    descent_trajectory=staged_axial_path,
                                    held_hand_q=held, limits=limits,
                                    socket_pose_robot=socket_pose_robot,
                                    lift_trajectory=lift,
                                    stop_on_first_geometry_failure=True,
                                    exact_distances=exact_distances)
                            if staged_sampled["sampled_clear"]:
                                return result(
                                    "sampled_planning_pass",
                                    transfer=staged_transfer,
                                    axial=staged_axial_path,
                                    audit=staged_sampled, waypoints=count)
                            sampled = staged_sampled
                            transfer = staged_transfer
                            axial = staged_axial_path
        return result("sampled_held_path_rejected",
                      transfer=transfer, axial=axial, audit=sampled,
                      waypoints=count)
    return result("sampled_planning_pass", transfer=transfer,
                  axial=axial, audit=sampled, waypoints=count)
