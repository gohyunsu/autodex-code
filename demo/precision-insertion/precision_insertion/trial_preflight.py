"""One fresh-key, pose-conditioned, candidate-by-candidate planning trial.

This is a read-only planning entry point. It neither captures the cameras nor
drives Franka/Inspire. It preserves AutoDex v8 grasp selection, reuses its
pickup planner, and requires the demo's insertion preflight for the chosen
candidate. No planning result is a physical grasp or insertion success label.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from autodex.utils.conversion import cart2se3

from .analytic_gripper import (
    analytic_franka_gripper_grasp_for_candidate,
    match_cylinder_tabletop_stem,
)
from .assets import AssetPaths
from .candidates import (planner_candidate_override, select_pose_candidates,
                         validate_catalog_session)
from .curobo_compat import install_curobo_planner_compat
from .config import TaskMode
from .end_effector import end_effector_spec, planner_end_effector_spec
from .endpoint import nominal_hold_poses
from .geometry import validate_se3
from .key_perception import KeyPoseObservation
from .next_trial_xy import compensated_key_hand_relation
from .path_audit import PathAuditLimits
from .planner_mode import cartesian_mode_from_planner
from .pose_selection import classify_key_tabletop_pose
from .preflight import InsertionPreflight, plan_insertion_after_pickup
from .repose_policy import assess_repose_options
from .targets import build_rigid_insertion_targets
from .table_surface import session_support_plane_robot
from .timing_profile import timed
from .world import build_trial_scene_from_session


PARALLEL_GRIPPER_CYLINDER_YAW_GAUGES_RAD = tuple(
    math.radians(value)
    for value in (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0))


def parallel_gripper_cylinder_yaw_gauges_rad() -> tuple[float, ...]:
    """Return the profile-selected symmetry gauges for cylinder preflight.

    The default remains the pose-aware search used by the general Robotiq
    runtime. A repeatability profile may supply an explicit comma-separated
    degree list to preserve one physically exercised hand--key relation.
    """
    value = os.environ.get("PRECISION_CYLINDER_YAW_GAUGES_DEG", "").strip()
    if not value:
        return PARALLEL_GRIPPER_CYLINDER_YAW_GAUGES_RAD
    try:
        degrees = tuple(float(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise ValueError(
            "PRECISION_CYLINDER_YAW_GAUGES_DEG must contain finite degrees"
        ) from exc
    if (not degrees or any(not math.isfinite(angle) for angle in degrees) or
            len(set(degrees)) != len(degrees)):
        raise ValueError(
            "PRECISION_CYLINDER_YAW_GAUGES_DEG must contain unique finite degrees")
    return tuple(math.radians(angle) for angle in degrees)


def _canonical_sha256(value: dict) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _pickup_timing_summary(pickup: Any) -> dict:
    """Keep stock planner timing with each attempted grasp, without new work."""
    timing = getattr(pickup, "timing", None)
    if not isinstance(timing, dict):
        return {}
    keys = (
        "load_candidates_s", "world_setup_s", "filter_s", "ik_s",
        "candidate_preflight_s", "approach_preflight_s",
        "lift_preflight_s", "candidate_preflight_overhead_s",
        "n_total", "n_collision", "n_world_collision", "n_self_collision",
        "n_valid", "n_ik_success", "n_plan_attempts",
        "n_lift_preflight_attempts", "n_lift_preflight_success",
    )
    result = {key: timing[key] for key in keys
              if type(timing.get(key)) in (int, float) and
              math.isfinite(timing[key])}
    failures = timing.get("jacobian_lift_failures")
    if isinstance(failures, dict):
        result["jacobian_lift_failures"] = dict(failures)
    return result


def _rejected_path_summary(trial: InsertionPreflight, *, planner,
                           targets) -> dict:
    """Retain why a failed sampled candidate was skipped, without dense paths.

    The selected candidate's full audit is saved elsewhere. Previously every
    rejected candidate lost its collision/clearance evidence, making a pose
    exhaustion or pilot-budget report impossible to diagnose afterward.
    """
    audit = trial.sampled_held_path_audit
    if (trial.status != "sampled_held_path_rejected" or
            not isinstance(audit, dict) or audit.get("sampled_clear") is not False or
            not isinstance(audit.get("failures"), list) or
            not audit["failures"] or
            not isinstance(audit.get("minimum_surface_distances_m"), dict)):
        raise ValueError("rejected sampled path lacks collision-audit evidence")
    failures = audit["failures"]
    if any(not isinstance(failure, dict) or
           not isinstance(failure.get("stage"), str) or
           not isinstance(failure.get("reason"), str)
           for failure in failures):
        raise ValueError("rejected sampled path has malformed failures")
    counts = Counter((row["stage"], row["reason"]) for row in failures)
    summary = {
        "failure_count": len(failures),
        "failure_counts": [
            {"stage": stage, "reason": reason, "count": count}
            for (stage, reason), count in sorted(counts.items())
        ],
        "first_failure": failures[0],
        "minimum_surface_distances_m": audit["minimum_surface_distances_m"],
        "geometry_scan_complete": audit.get("geometry_scan_complete", True),
        "sample_counts": {
            "lift": None if trial.lift_trajectory is None else
            len(trial.lift_trajectory),
            "transfer": None if trial.transfer_trajectory is None else
            len(trial.transfer_trajectory),
            "axial": None if trial.axial_trajectory is None else
            len(trial.axial_trajectory),
        },
        "scope": "sampled_numerical_rejection_not_physical_failure",
    }
    first = failures[0]
    path = {
        "lift": trial.lift_trajectory,
        "transfer": trial.transfer_trajectory,
        "descent": trial.axial_trajectory,
    }.get(first["stage"])
    sample = first.get("sample")
    if (path is not None and type(sample) is int and
            0 <= sample < len(path)):
        q = np.asarray(path[sample], dtype=float)
        expected_dof = planner_end_effector_spec(planner).arm_dof + len(trial.held_hand_q)
        if q.shape != (expected_dof,) or not np.all(np.isfinite(q)):
            raise ValueError(
                f"rejected path sample lacks finite {expected_dof}-DOF state")
        wrist = validate_se3(planner.fk_wrist(q), name="failed wrist FK")
        key = validate_se3(
            wrist @ np.linalg.inv(targets.T_key_hand),
            name="rigid failed key FK")
        summary["first_failure_sample_q"] = q.tolist()
        summary["first_failure_T_robot_key"] = key.tolist()
        summary["first_failure_geometry_scope"] = (
            "rigid_nominal_key_hand_transform_not_measured_post_squeeze")
    return summary


@dataclass(frozen=True)
class TrialPreflight:
    status: str
    pose_class: dict
    attempted_candidates: tuple[dict, ...]
    selected_candidate_key: tuple[str, str, str] | None
    repose_target_stems: tuple[str, ...]
    insertion_plan: InsertionPreflight | None
    pickup_plan: Any | None
    trial_scene: dict
    key_observation_id: str
    key_capture_timestamp_s: float
    start_q_acquisition_timestamp_s: float
    max_key_state_skew_s: float
    key_pose_world: np.ndarray
    live_start_q: np.ndarray
    attempted_before_trial: tuple[tuple[str, str, str], ...]
    covered_scenes: tuple[int, ...]
    limits: PathAuditLimits
    max_pose_error_deg: float
    axial_waypoint_step_m: float
    max_candidate_attempts: int | None
    session_calibration_sha256: str
    catalog_sha256: str
    wrist_correction_socket_m: tuple[float, float] = (0.0, 0.0)
    repose_assessment: dict | None = None
    cartesian_planner_mode: str = "default"
    nominal_insertion_T_key_hand: np.ndarray | None = None
    selected_insertion_T_key_hand: np.ndarray | None = None
    cylinder_yaw_gauge_socket_rad: float = 0.0

    def to_record(self) -> dict:
        return {
            "schema": "precision_insertion_trial_preflight_v2",
            "status": self.status,
            "pose_class": self.pose_class,
            "attempted_candidates": list(self.attempted_candidates),
            "selected_candidate_key": (
                None if self.selected_candidate_key is None
                else list(self.selected_candidate_key)),
            "repose_target_stems": list(self.repose_target_stems),
            "repose_assessment": self.repose_assessment,
            "insertion_plan": (None if self.insertion_plan is None
                               else self.insertion_plan.to_record()),
            "key_observation_id": self.key_observation_id,
            "key_capture_timestamp_s": self.key_capture_timestamp_s,
            "start_q_acquisition_timestamp_s": self.start_q_acquisition_timestamp_s,
            "max_key_state_skew_s": self.max_key_state_skew_s,
            "key_pose_world": self.key_pose_world.tolist(),
            "live_start_q": self.live_start_q.tolist(),
            "attempted_before_trial": [list(key)
                                       for key in self.attempted_before_trial],
            "covered_scenes": list(self.covered_scenes),
            "limits": vars(self.limits).copy(),
            "max_pose_error_deg": self.max_pose_error_deg,
            "axial_waypoint_step_m": self.axial_waypoint_step_m,
            "max_candidate_attempts": self.max_candidate_attempts,
            "session_calibration_sha256": self.session_calibration_sha256,
            "catalog_sha256": self.catalog_sha256,
            "wrist_correction_socket_m": list(self.wrist_correction_socket_m),
            "cartesian_planner_mode": self.cartesian_planner_mode,
            "nominal_insertion_T_key_hand": (
                None if self.nominal_insertion_T_key_hand is None else
                self.nominal_insertion_T_key_hand.tolist()),
            "selected_insertion_T_key_hand": (
                None if self.selected_insertion_T_key_hand is None else
                self.selected_insertion_T_key_hand.tolist()),
            "cylinder_yaw_gauge_socket_rad": (
                self.cylinder_yaw_gauge_socket_rad),
            "scope": "read_only_planning_not_camera_or_robot_execution",
            "robot_ready": False,
        }


def admitted_key_pose_robot(trial: TrialPreflight) -> np.ndarray:
    """Return the table-supported key pose actually admitted for planning.

    ``key_pose_world`` intentionally retains the raw perception result. The
    stock scene builder can raise a slightly table-penetrating estimate onto
    the measured support plane. Physical return/reset must use the resulting
    scene target rather than reconstructing the uncorrected perception input.
    """
    target = trial.trial_scene.get("mesh", {}).get("target")
    if not isinstance(target, dict):
        raise ValueError("trial scene has no admitted key target")
    pose = np.asarray(target.get("pose"), dtype=np.float64)
    if pose.shape != (7,) or not np.all(np.isfinite(pose)):
        raise ValueError("trial scene admitted key pose is invalid")
    return validate_se3(cart2se3(pose), name="admitted tabletop key pose")


def write_trial_preflight_artifacts(
    result: TrialPreflight, output_dir: Path,
) -> Path:
    """Save a new planning report, frozen trial scene and any dense paths.

    The directory is created exclusively; no previous planning run is
    overwritten. A partial directory after an I/O error remains for audit.
    Saving trajectories does not authorize their physical replay.
    """
    target = Path(output_dir).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(exist_ok=False)
    scene_bytes = (json.dumps(result.trial_scene, indent=2,
                              sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    (target / "trial_scene.json").write_bytes(scene_bytes)
    report = result.to_record()
    report["artifacts"] = {
        "trial_scene": "trial_scene.json",
        "trial_scene_sha256": hashlib.sha256(scene_bytes).hexdigest(),
    }
    if result.insertion_plan is not None:
        if result.pickup_plan is None:
            raise ValueError("insertion plan has no original AutoDex pickup plan")
        plan = result.insertion_plan
        if any(path is None for path in (
                plan.lift_trajectory, plan.transfer_trajectory,
                plan.axial_trajectory)):
            raise ValueError("selected insertion plan has missing trajectories")
        pickup = result.pickup_plan
        if (not pickup.success or result.selected_candidate_key is None or
                tuple(pickup.scene_info) != result.selected_candidate_key):
            raise ValueError("selected pickup plan differs from selected v8 grasp")
        pregrasp = np.asarray(pickup.pregrasp_pose, dtype=np.float64)
        grasp = np.asarray(pickup.grasp_pose, dtype=np.float64)
        wrist = np.asarray(pickup.wrist_se3, dtype=np.float64)
        spec = end_effector_spec()
        if (pregrasp.shape != (spec.hand_dof,) or
                grasp.shape != (spec.hand_dof,) or
                wrist.shape != (4, 4) or
                not all(np.all(np.isfinite(array)) for array in
                        (pregrasp, grasp, wrist))):
            raise ValueError("selected pickup hand/wrist command is invalid")
        filename = "planned_trajectories.npz"
        path = target / filename
        np.savez_compressed(
            path,
            pickup_approach=np.asarray(pickup.traj, dtype=np.float64),
            pickup_pregrasp=pregrasp, pickup_grasp=grasp,
            pickup_wrist=wrist,
            held_lift=np.asarray(plan.lift_trajectory, dtype=np.float64),
            transfer=np.asarray(plan.transfer_trajectory, dtype=np.float64),
            axial=np.asarray(plan.axial_trajectory, dtype=np.float64),
            held_hand_q=np.asarray(plan.held_hand_q, dtype=np.float64),
        )
        report["artifacts"]["planned_trajectories"] = filename
        report["artifacts"]["planned_trajectories_sha256"] = (
            hashlib.sha256(path.read_bytes()).hexdigest())
    with (target / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return target


def plan_fresh_key_trial(
    *, planner, mode: TaskMode, shared_root: Path, calibration,
    catalog: dict, key_pose_world: np.ndarray,
    key_observation_id: str, key_capture_timestamp_s: float,
    live_start_q: np.ndarray, start_q_acquisition_timestamp_s: float,
    max_key_state_skew_s: float, limits: PathAuditLimits,
    max_pose_error_deg: float, axial_waypoint_step_m: float,
    attempted: tuple[tuple[str, str, str], ...] = (),
    covered_scenes: tuple[int, ...] = (),
    max_candidate_attempts: int | None = None,
    max_reset_center_drift_m: float | None = None,
    max_reset_axis_tilt_deg: float | None = None,
    reset_candidate_root: Path | None = None,
    attempted_reset: tuple[tuple[int, str, str], ...] = (),
    preferred_candidate: tuple[str, str, str] | None = None,
    upright_cylinder_only: bool = False,
    retry_candidate: tuple[str, str, str] | None = None,
    retry_pose_stem: str | None = None,
    retry_wrist_correction_socket_m: tuple[float, float] = (0.0, 0.0),
) -> TrialPreflight:
    """Plan one scene from an explicitly fresh pose, trying grasps in order.

    Candidate exhaustion can suggest other tabletop stems, but never executes
    repose/reorientation. A stale or incomplete catalogue cannot trigger
    those transitions. CUDA faults and contradictory planner outputs propagate
    instead of being treated as ordinary candidate failures.
    """
    root = Path(shared_root).expanduser().resolve()
    validate_catalog_session(catalog, mode=mode,
                             session_record=calibration.record)
    if Path(catalog["shared_root"]).expanduser().resolve() != root:
        raise ValueError("catalog shared root differs from trial shared root")
    if (retry_candidate is None) != (retry_pose_stem is None):
        raise ValueError("retry grasp and tabletop pose must be paired")
    if retry_candidate is not None and (
            not isinstance(retry_candidate, tuple) or
            len(retry_candidate) != 3 or
            not all(isinstance(part, str) and part for part in retry_candidate) or
            not isinstance(retry_pose_stem, str) or not retry_pose_stem):
        raise ValueError("retry grasp needs one v8 key and tabletop pose")
    retry_correction = np.asarray(retry_wrist_correction_socket_m, dtype=float)
    if (retry_correction.shape != (2,) or
            not np.all(np.isfinite(retry_correction)) or
            (retry_candidate is None and np.any(retry_correction))):
        raise ValueError("retry wrist correction needs one selected v8 grasp")
    pose_world = validate_se3(key_pose_world, name="fresh key pose_world")
    if not isinstance(key_observation_id, str) or not key_observation_id:
        raise ValueError("fresh key observation ID is required")
    timestamp = float(key_capture_timestamp_s)
    if not math.isfinite(timestamp):
        raise ValueError("key acquisition timestamp must be finite")
    observed_socket = calibration.record.get("socket_observations")
    if not isinstance(observed_socket, list) or not observed_socket:
        raise ValueError("session has no timestamped socket observations")
    last_socket_time = max(float(row["timestamp_s"])
                           for row in observed_socket)
    if timestamp <= last_socket_time:
        raise ValueError("fresh key exposure must follow frozen socket measurement")
    state_time = float(start_q_acquisition_timestamp_s)
    skew_limit = float(max_key_state_skew_s)
    if (not math.isfinite(state_time) or not math.isfinite(skew_limit) or
            skew_limit <= 0 or state_time <= last_socket_time or
            abs(state_time - timestamp) > skew_limit):
        raise ValueError("start joints and key exposure are not time-aligned")
    spec = end_effector_spec()
    start = np.asarray(live_start_q, dtype=np.float64)
    if start.shape != (spec.full_dof,) or not np.all(np.isfinite(start)):
        raise ValueError(
            f"live FR3/{spec.name} start state must contain "
            f"{spec.full_dof} finite joints")
    if max_candidate_attempts is not None and max_candidate_attempts < 1:
        raise ValueError("max_candidate_attempts must be positive")
    if type(upright_cylinder_only) is not bool:
        raise ValueError("upright_cylinder_only must be a boolean")
    if ((max_reset_center_drift_m is None) !=
            (max_reset_axis_tilt_deg is None)):
        raise ValueError("both reset pose-fidelity limits must be supplied")
    if max_reset_center_drift_m is not None and (
            not math.isfinite(float(max_reset_center_drift_m)) or
            float(max_reset_center_drift_m) <= 0 or
            not math.isfinite(float(max_reset_axis_tilt_deg)) or
            float(max_reset_axis_tilt_deg) <= 0):
        raise ValueError("reset pose-fidelity limits must be finite and positive")
    if (not math.isfinite(float(axial_waypoint_step_m)) or
            not 0 < float(axial_waypoint_step_m) <= 0.005):
        raise ValueError("axial waypoint step must be finite and <= 5 mm")
    limits.validate()
    attempted_keys = tuple(tuple(str(part) for part in key)
                           for key in attempted)
    covered_ids = tuple(int(value) for value in covered_scenes)

    with timed("planning.scene_build", phase="planning"):
        scene = build_trial_scene_from_session(
            mode=mode, shared_root=root, calibration=calibration,
            key_pose_world=pose_world, max_axis_error_deg=max_pose_error_deg)
    pose_robot = validate_se3(cart2se3(np.asarray(
        scene["mesh"]["target"]["pose"], dtype=float)),
        name="fresh trial T_robot_key")
    support_normal_robot = None
    with timed("planning.pose_classification", phase="planning"):
        if spec.is_parallel_gripper:
            if mode.family != "cylinder":
                raise ValueError(
                    "the deterministic Franka-gripper runtime currently "
                    "supports the cylindrical key mode")
            support_normal_robot, _ = session_support_plane_robot(calibration)
            pose_class = match_cylinder_tabletop_stem(
                pose_robot, tabletop_dir=AssetPaths(root, mode).key_tabletop_dir,
                table_normal_robot=support_normal_robot)
        else:
            pose_class = classify_key_tabletop_pose(
                mode=mode, shared_root=root, pose_robot_key=pose_robot,
                max_rotation_error_deg=max_pose_error_deg)
    stem = pose_class["stem"]
    with timed("planning.catalog_select", phase="planning", kind="io",
               tabletop_pose_stem=stem):
        selected = select_pose_candidates(
            catalog, expected_mode=mode, tabletop_pose_stem=stem,
            attempted=attempted_keys, covered_scenes=covered_ids)

    def alternative_stems() -> tuple[str, ...]:
        candidates = sorted({row["tabletop_pose_stem"]
                             for row in catalog["candidates"]
                             if row.get("eligible") and
                             row.get("tabletop_pose_stem") != stem})
        available = []
        for candidate_stem in candidates:
            other = select_pose_candidates(
                catalog, expected_mode=mode,
                tabletop_pose_stem=candidate_stem,
                attempted=attempted_keys, covered_scenes=covered_ids)
            if other["status"] == "catalog_stale":
                raise ValueError("catalog became stale while checking repose targets")
            if other["status"] == "candidates_available":
                available.append(candidate_stem)
        return tuple(available)

    rows: list[dict] = []
    selected_key = None
    selected_correction = (0.0, 0.0)
    selected_nominal_insertion_relation = None
    selected_insertion_relation = None
    selected_yaw_gauge = 0.0
    pickup_plan = None
    insertion_plan = None
    status = ""
    repose = ()
    repose_assessment = None
    if selected["status"] in {"catalog_incomplete", "catalog_stale"}:
        status = "catalog_unavailable"
    elif upright_cylinder_only and mode.family == "cylinder" and stem != "000":
        upright = select_pose_candidates(
            catalog, expected_mode=mode, tabletop_pose_stem="000",
            attempted=attempted_keys, covered_scenes=covered_ids)
        if upright["status"] in {"catalog_incomplete", "catalog_stale"}:
            status = "catalog_unavailable"
        else:
            repose = (("000",) if upright["status"] == "candidates_available"
                      else ())
            status = ("repose_required_unplanned" if repose
                      else "no_eligible_pose_in_catalog")
    elif selected["status"] == "no_eligible_in_screened_pool":
        repose = alternative_stems()
        status = ("repose_required_unplanned" if repose
                  else "no_eligible_pose_in_catalog")
    elif selected["status"] != "candidates_available":
        raise ValueError(f"unexpected candidate selection: {selected['status']}")
    else:
        candidates = list(selected["candidates"])
        if retry_candidate is not None and stem == retry_pose_stem:
            candidates = [row for row in candidates
                          if tuple(row["key"]) == retry_candidate]
            if not candidates:
                status = "repeat_grasp_unavailable"
        if preferred_candidate is not None:
            if (not isinstance(preferred_candidate, tuple) or
                    len(preferred_candidate) != 3):
                raise ValueError("preferred v8 candidate must be a three-part key")
            candidates.sort(key=lambda row: tuple(row["key"]) != preferred_candidate)
        budgeted = (candidates if max_candidate_attempts is None
                    else candidates[:max_candidate_attempts])
        for candidate in budgeted:
            key = tuple(candidate["key"])
            candidate_id = "/".join(key)
            with timed("planning.candidate_load", phase="planning", kind="io",
                       candidate_id=candidate_id):
                analytic_grasp = None
                if spec.is_parallel_gripper:
                    assert support_normal_robot is not None
                    analytic_grasp = analytic_franka_gripper_grasp_for_candidate(
                        pose_robot,
                        table_normal_robot=support_normal_robot,
                        identifier=key, end_effector=spec.name)
                    override = analytic_grasp.candidate_override(identifier=key)
                else:
                    override = planner_candidate_override(
                        catalog=catalog, selected=[candidate], mode=mode,
                        session_record=calibration.record,
                        pose_robot_key=pose_robot,
                        tabletop_pose_stem=stem)
            if len(override[0]) != 1 or tuple(override[3][0]) != key:
                raise ValueError("v8 loader did not return exactly the selected grasp")
            install_curobo_planner_compat()
            planner.set_start_state(start)
            with timed("planning.v8_pickup", phase="planning", kind="planning",
                       candidate_id=candidate_id):
                pickup = planner.plan(
                    scene, mode.key_object, "v8", hand=spec.asset_namespace,
                    skip_done=False, success_only=False,
                    candidate_override=override)
            row = {"key": list(key), "pickup_preflight_pass": bool(pickup.success),
                   "insertion_preflight_status": None,
                   "pickup_timing": _pickup_timing_summary(pickup)}
            if not pickup.success:
                rows.append(row)
                continue
            if tuple(pickup.scene_info) != key:
                raise ValueError("AutoDex selected a grasp outside the one-grasp override")
            base_hand_in_key = (
                analytic_grasp.T_key_hand_insertion_gauge.copy()
                if analytic_grasp is not None else
                validate_se3(np.load(
                    Path(candidate["candidate_dir"]) / "wrist_se3.npy",
                    allow_pickle=False), name="v8 T_key_hand"))
            pickup_hand_in_key = (
                analytic_grasp.T_key_hand.copy()
                if analytic_grasp is not None else base_hand_in_key.copy())
            correction = (tuple(map(float, retry_correction))
                          if key == retry_candidate and stem == retry_pose_stem
                          else (0.0, 0.0))
            hold_options = nominal_hold_poses(
                pickup.pregrasp_pose, pickup.grasp_pose)
            hold = next(iter(hold_options.values()))
            yaw_gauges = (
                parallel_gripper_cylinder_yaw_gauges_rad()
                if spec.is_parallel_gripper and mode.family == "cylinder"
                else (0.0,))
            yaw_attempts = []
            accepted_relation = None
            accepted_yaw = None
            trial = None
            targets = None
            for yaw_gauge in yaw_gauges:
                hand_in_key = base_hand_in_key.copy()
                if correction != (0.0, 0.0):
                    hand_in_key = compensated_key_hand_relation(
                        mode=mode, shared_root=root,
                        T_key_hand=hand_in_key,
                        wrist_correction_socket_m=correction,
                        cylinder_yaw_gauge_socket_rad=yaw_gauge)
                targets = build_rigid_insertion_targets(
                    mode=mode, shared_root=root, calibration=calibration,
                    T_key_hand=hand_in_key,
                    cylinder_yaw_gauge_socket_rad=yaw_gauge)
                with timed(
                        "planning.nominal_insertion", phase="planning",
                        kind="planning", candidate_id=candidate_id,
                        cylinder_yaw_gauge_deg=math.degrees(yaw_gauge)):
                    trial = plan_insertion_after_pickup(
                        planner=planner, pickup_plan=pickup, trial_scene=scene,
                        shared_root=root, calibration=calibration,
                        targets=targets,
                        pickup_T_key_hand=pickup_hand_in_key,
                        held_hand_q=hold,
                        held_hand_source="commanded_nominal",
                        limits=limits,
                        axial_waypoint_step_m=axial_waypoint_step_m,
                        exact_distances=False)
                gauge_status = trial.status
                gauge_row = {
                    "cylinder_yaw_gauge_socket_rad": float(yaw_gauge),
                    "cylinder_yaw_gauge_socket_deg": float(
                        math.degrees(yaw_gauge)),
                    "status": gauge_status,
                    "planner_queries": [
                        dict(query) for query in trial.planner_query_records],
                }
                if trial.status == "sampled_held_path_rejected":
                    gauge_row["sampled_audit_rejection"] = (
                        _rejected_path_summary(
                            trial, planner=planner, targets=targets))
                if trial.sampled_planning_pass and mode.family == "cylinder":
                    from .socket_release import check_socket_opening
                    with timed(
                            "planning.nominal_socket_opening",
                            phase="planning", kind="planning",
                            candidate_id=candidate_id,
                            cylinder_yaw_gauge_deg=math.degrees(yaw_gauge)):
                        _, opening_check = check_socket_opening(
                            planner, calibration.collision_scene,
                            trial.axial_trajectory[-1], limits)
                    gauge_row["socket_opening_preflight"] = opening_check
                    if not opening_check["all_feasible"]:
                        gauge_status = "socket_opening_collision"
                        gauge_row["status"] = gauge_status
                yaw_attempts.append(gauge_row)
                if gauge_status == "sampled_planning_pass":
                    accepted_relation = hand_in_key.copy()
                    accepted_yaw = float(yaw_gauge)
                    break
            assert trial is not None and targets is not None
            final_gauge = yaw_attempts[-1]
            row["insertion_preflight_status"] = final_gauge["status"]
            row["insertion_planner_queries"] = final_gauge[
                "planner_queries"]
            row["cylinder_yaw_gauge_socket_rad"] = final_gauge[
                "cylinder_yaw_gauge_socket_rad"]
            if len(yaw_attempts) > 1:
                row["cylinder_yaw_gauge_attempts"] = yaw_attempts
            if "sampled_audit_rejection" in final_gauge:
                row["sampled_audit_rejection"] = final_gauge[
                    "sampled_audit_rejection"]
            if "socket_opening_preflight" in final_gauge:
                row["socket_opening_preflight"] = final_gauge[
                    "socket_opening_preflight"]
            rows.append(row)
            if accepted_relation is not None:
                selected_key = key
                selected_correction = correction
                selected_nominal_insertion_relation = base_hand_in_key.copy()
                selected_insertion_relation = accepted_relation
                selected_yaw_gauge = accepted_yaw
                pickup_plan = pickup
                insertion_plan = trial
                status = "sampled_planning_pass"
                break
        if not status:
            if len(budgeted) < len(candidates):
                status = "candidate_budget_exhausted"
            elif retry_candidate is not None and stem == retry_pose_stem:
                status = "repeat_grasp_unavailable"
            else:
                repose = alternative_stems()
                status = ("repose_required_unplanned" if repose
                          else "planning_exhausted_current_pose")

    if repose and (reset_candidate_root is not None or
                   max_reset_center_drift_m is not None):
        repose_assessment = assess_repose_options(
            shared_root=root, mode=mode, catalog=catalog,
            current_pose_stem=stem, target_stems=repose,
            T_robot_key=pose_robot,
            max_center_in_hand_drift_m=max_reset_center_drift_m,
            max_symmetry_axis_tilt_deg=max_reset_axis_tilt_deg,
            attempted_insertion=attempted_keys,
            covered_scenes=covered_ids,
            attempted_reset=attempted_reset,
            candidate_root=reset_candidate_root)
        if repose_assessment["status"] == "catalog_unavailable":
            status = "catalog_unavailable"
        elif repose_assessment["status"] == "no_executable_repose_path":
            status = "repose_assets_unavailable"
        elif repose_assessment["status"] == (
                "staged_reset_seed_requires_install_and_full_chain_preflight"):
            status = "repose_staged_only_unplanned"

    return TrialPreflight(
        status=status, pose_class=pose_class,
        attempted_candidates=tuple(rows), selected_candidate_key=selected_key,
        repose_target_stems=repose, insertion_plan=insertion_plan,
        pickup_plan=pickup_plan, trial_scene=scene,
        key_observation_id=key_observation_id,
        key_capture_timestamp_s=timestamp,
        start_q_acquisition_timestamp_s=state_time,
        max_key_state_skew_s=skew_limit,
        key_pose_world=pose_world,
        live_start_q=start.copy(),
        attempted_before_trial=attempted_keys,
        covered_scenes=covered_ids,
        limits=limits, max_pose_error_deg=float(max_pose_error_deg),
        axial_waypoint_step_m=float(axial_waypoint_step_m),
        max_candidate_attempts=max_candidate_attempts,
        session_calibration_sha256=_canonical_sha256(calibration.record),
        catalog_sha256=_canonical_sha256(catalog),
        wrist_correction_socket_m=selected_correction,
        repose_assessment=repose_assessment,
        cartesian_planner_mode=cartesian_mode_from_planner(planner),
        nominal_insertion_T_key_hand=selected_nominal_insertion_relation,
        selected_insertion_T_key_hand=selected_insertion_relation,
        cylinder_yaw_gauge_socket_rad=selected_yaw_gauge,
    )


def plan_admitted_key_trial(
    *, key_observation: KeyPoseObservation,
    start_q_acquisition_timestamp_s: float,
    max_key_state_skew_s: float,
    **planning_kwargs,
) -> TrialPreflight:
    """Feed a bound, multi-view key measurement into the existing v8 trial.

    The older ``plan_fresh_key_trial`` also serves saved offline replays and
    accepts one asserted timestamp. A live caller should enter here so the
    measured robot state is checked against the *entire* multi-camera time
    interval, including each camera's stated timing uncertainty.
    """
    if not isinstance(key_observation, KeyPoseObservation):
        raise TypeError("live trial needs an admitted KeyPoseObservation")
    mode = planning_kwargs.get("mode")
    if (not isinstance(mode, TaskMode) or
            mode.key_object != key_observation.key_object or
            mode.family != key_observation.family):
        raise ValueError("observed key identity differs from selected task mode")
    key_observation.require_state_alignment(
        state_timestamp_s=start_q_acquisition_timestamp_s,
        maximum_skew_s=max_key_state_skew_s)
    return plan_fresh_key_trial(
        key_pose_world=key_observation.pose_world,
        key_observation_id=key_observation.capture_id,
        key_capture_timestamp_s=(
            key_observation.selected_acquisition_timestamp_s),
        start_q_acquisition_timestamp_s=start_q_acquisition_timestamp_s,
        max_key_state_skew_s=max_key_state_skew_s,
        **planning_kwargs)
