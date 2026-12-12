#!/usr/bin/env python3
"""Extract a cylindrical key that settled to the bottom of its socket.

The normal insertion grasp cannot be translated farther into the socket: its
Robotiq fingers meet the rim immediately below the 20 mm verification pose.
This recovery uses the repository-owned seated-key top-down grasp asset on the
exposed upper part of the key. The eight cylinder-symmetry-equivalent tangent
yaws are tested by the normal AutoDex pickup planner; none can become a side
approach. A passing grasp must also admit a rigid socket-axis withdrawal, a
carry to a reset hover above the original tabletop XY, release, and clear-view
retract before any command is sent. The landed pose is intentionally left to
fresh perception in the next trial.

Plan-only is the default. ``--execute`` replays the selected complete bundle.
No VLM/task label is produced by this recovery utility.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


SCHEMA = "precision_insertion_seated_key_top_down_extraction_plan_v2"
EXECUTION_SCHEMA = "precision_insertion_seated_key_top_down_extraction_execution_v2"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_new(path: Path, value: dict) -> None:
    def json_value(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, dict):
            return {str(key): json_value(entry)
                    for key, entry in item.items()}
        if isinstance(item, (list, tuple)):
            return [json_value(entry) for entry in item]
        return item

    with path.open("x", encoding="utf-8") as stream:
        json.dump(json_value(value), stream, indent=2, sort_keys=True,
                  allow_nan=False)
        stream.write("\n")


def _path(value, name: str, full_dof: int | None = None) -> np.ndarray:
    if full_dof is None:
        from precision_insertion.end_effector import end_effector_spec
        full_dof = end_effector_spec().full_dof
    result = np.asarray(value, dtype=np.float64)
    if (result.ndim != 2 or result.shape[1] != full_dof or len(result) < 2 or
            not np.isfinite(result).all()):
        raise ValueError(f"{name} is not a finite full-DOF path")
    return result.copy()


def _candidate_report(pickup) -> dict:
    timing = pickup.timing if isinstance(pickup.timing, dict) else {}
    return {
        "pickup_success": bool(pickup.success),
        "n_world_collision": timing.get("n_world_collision"),
        "n_self_collision": timing.get("n_self_collision"),
        "n_ik_success": timing.get("n_ik_success"),
        "n_plan_attempts": timing.get("n_plan_attempts"),
        "jacobian_lift_failures": timing.get("jacobian_lift_failures"),
    }


def _seated_extraction_admission(attempt: Path, result: dict) -> dict:
    """Prove that this attempt may use seated-key extraction."""
    attempt = attempt.resolve()
    episode_id = result.get("episode_id")
    if episode_id != attempt.name:
        raise ValueError("result episode does not match attempt directory")
    if result.get("success") is True:
        return {"source": "saved_successful_attempt",
                "outcome_label_changed": False}
    if result.get("success") is not None or result.get("status") != "in_progress":
        raise ValueError("seated extraction needs a saved successful attempt")

    deferred_path = attempt / "successful_key_extraction_deferred.json"
    if not deferred_path.is_file():
        raise ValueError(
            "in-progress seated extraction needs deferred release evidence")
    deferred = json.loads(deferred_path.read_text(encoding="utf-8"))
    if deferred.get("schema") != "precision_insertion_deferred_radial_extraction_v1":
        raise ValueError("deferred extraction schema is invalid")
    if deferred.get("attempt_id") != episode_id:
        raise ValueError("deferred extraction belongs to another attempt")
    if deferred.get("planning_stage") != "after_successful_release_and_clear_view":
        raise ValueError("deferred extraction was not saved after release/clear")

    expected_release = (attempt / "socket_release_plan" / "report.json").resolve()
    release_binding = deferred.get("release_plan")
    if not isinstance(release_binding, dict):
        raise ValueError("deferred extraction lacks a release-plan binding")
    if (Path(release_binding.get("path", "")).resolve() != expected_release or
            not expected_release.is_file()):
        raise ValueError("deferred extraction release-plan path is invalid")
    if release_binding.get("sha256") != _sha(expected_release):
        raise ValueError("deferred extraction release-plan digest changed")

    execution_path = attempt / "guarded_insertion_execution.json"
    if not execution_path.is_file():
        raise ValueError("deferred extraction lacks completed insertion evidence")
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    if execution.get("attempt_id") != episode_id:
        raise ValueError("insertion execution belongs to another attempt")
    completed_at = execution.get("completed_at_s")
    if not isinstance(completed_at, (int, float)) or not np.isfinite(completed_at):
        raise ValueError("insertion execution is not complete")
    return {
        "source": "deferred_after_release_and_clear_view",
        "deferred_record": {"path": str(deferred_path),
                            "sha256": _sha(deferred_path)},
        "guarded_insertion_execution": {
            "path": str(execution_path), "sha256": _sha(execution_path)},
        "outcome_label_changed": False,
    }


def _context(
    attempt: Path, *, current_calibration_path: Path | None = None,
):
    from autodex.utils.robot_config import FR3_CLEAR_VIEW, XARM_CLEAR_VIEW
    from autodex.utils.conversion import cart2se3, se32cart
    from precision_insertion.assets import AssetPaths
    from precision_insertion.calibration import load_session_calibration
    from precision_insertion.config import select_mode
    from precision_insertion.end_effector import end_effector_spec
    from precision_insertion.geometry import validate_se3
    from precision_insertion.path_audit import PathAuditLimits
    from precision_insertion.socket_release import verify_socket_release_plan
    from precision_insertion.zerodex_franka_integration import (
        load_zerodex_clear_view,
    )
    from recover_successful_insertion import _assemble

    spec = end_effector_spec()
    robot_config = os.environ.get("PRECISION_ROBOT_CONFIG")
    if robot_config and spec.robot_arm == "franka":
        FR3_CLEAR_VIEW[:] = load_zerodex_clear_view(Path(robot_config))
    result = json.loads((attempt / "result.json").read_text(encoding="utf-8"))
    recovery_admission = _seated_extraction_admission(attempt, result)
    mode_row = result["mode"]
    mode = select_mode(mode_row["family"], mode_row["gap_mm"])
    if mode.family != "cylinder":
        raise ValueError("seated radial extraction currently needs cylinder mode")
    session_run = Path(result["session_run"]).resolve()
    session_root = session_run.parent
    endpoint_catalog = json.loads(
        (session_root / "endpoint_catalog.json").read_text(encoding="utf-8"))
    shared_root = Path(endpoint_catalog["shared_root"]).resolve()
    source_calibration_path = session_root / "frozen_session_calibration.json"
    source_calibration = load_session_calibration(
        source_calibration_path, mode=mode, shared_root=shared_root)
    if current_calibration_path is None:
        calibration_path = source_calibration_path
        calibration = source_calibration
    else:
        calibration_path = current_calibration_path.expanduser().resolve()
        calibration = load_session_calibration(
            calibration_path, mode=mode, shared_root=shared_root)

    binding = json.loads(
        (attempt / "preflight_binding.json").read_text(encoding="utf-8"))
    preflight_report_path = Path(binding["preflight_report"]).resolve()
    if _sha(preflight_report_path) != binding["preflight_report_sha256"]:
        raise ValueError("saved successful preflight changed")
    preflight = json.loads(preflight_report_path.read_text(encoding="utf-8"))
    trial_scene_path = preflight_report_path.parent / preflight["artifacts"][
        "trial_scene"]
    if _sha(trial_scene_path) != preflight["artifacts"]["trial_scene_sha256"]:
        raise ValueError("saved successful trial scene changed")
    original_scene = json.loads(trial_scene_path.read_text(encoding="utf-8"))
    original_key = validate_se3(cart2se3(np.asarray(
        original_scene["mesh"]["target"]["pose"], dtype=float)),
        name="saved original tabletop key pose")

    release_path = attempt / "socket_release_plan" / "report.json"
    release, _ = verify_socket_release_plan(release_path)
    source_inserted_key = validate_se3(
        release["inserted_key_pose_robot"], name="saved 20 mm key pose")
    socket_delta = validate_se3(
        calibration.socket_pose_robot @
        np.linalg.inv(source_calibration.socket_pose_robot),
        name="current-from-saved socket transform")
    inserted_key = validate_se3(
        socket_delta @ source_inserted_key, name="current 20 mm key pose")
    handoff = json.loads(Path(release["handoff"]["path"]).read_text(
        encoding="utf-8"))
    postlift = json.loads(Path(handoff["postlift_report_path"]).read_text(
        encoding="utf-8"))
    source_insertion_axis = np.asarray(
        postlift["targets"]["insertion_axis_robot"], dtype=float)
    insertion_axis = socket_delta[:3, :3] @ source_insertion_axis
    insertion_axis /= np.linalg.norm(insertion_axis)
    geometry_path = AssetPaths(shared_root, mode).task_geometry
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    verification_depth = float(geometry["verification_insertion_depth_m"])
    seated_depth = float(geometry["nominal_insertion_depth_m"])
    settling = seated_depth - verification_depth
    if settling <= 0:
        raise ValueError("CAD seated depth must exceed verification depth")
    seated_key = inserted_key.copy()
    seated_key[:3, 3] += settling * insertion_axis
    seated_scene = copy.deepcopy(calibration.collision_scene)
    seated_scene.setdefault("mesh", {})["target"] = {
        "file_path": release["inserted_key_mesh"]["path"],
        "pose": se32cart(seated_key).tolist(),
    }

    saved_record, saved_paths = _assemble(
        attempt,
        require_saved_success=(
            recovery_admission["source"] == "saved_successful_attempt"))
    start = _path(saved_paths["approach_clear_to_preinsert"],
                  "saved clear-view approach")[0]
    limits = PathAuditLimits(**preflight["limits"])
    limits.validate()
    return {
        "result": result, "mode": mode, "shared_root": shared_root,
        "spec": spec,
        "calibration": calibration, "calibration_path": calibration_path,
        "source_calibration_path": source_calibration_path,
        "preflight_report_path": preflight_report_path,
        "release_path": release_path, "geometry_path": geometry_path,
        "original_scene": original_scene, "original_key": original_key,
        "seated_scene": seated_scene, "seated_key": seated_key,
        "insertion_axis": insertion_axis, "seated_depth": seated_depth,
        "verification_depth": verification_depth, "settling": settling,
        "start": start, "limits": limits, "saved_record": saved_record,
        "recovery_admission": recovery_admission,
    }


def _plan(
    attempt: Path, *, withdrawal_travel_m: float, planner=None,
    drop_xy_robot_m: tuple[float, float] | None = None,
    drop_bottom_clearance_m: float = .080,
    current_socket_calibration_path: Path | None = None,
) -> tuple[Path, dict[str, np.ndarray]]:
    from autodex.utils.robot_config import FR3_CLEAR_VIEW
    from autodex.utils.tabletop_geometry import table_surface_z
    from precision_insertion.analytic_gripper import (
        UPRIGHT_APPROACH_VARIANTS,
        fixed_robotiq_cylinder_top_down_grasp,
        load_fixed_top_down_grasp_asset,
    )
    from precision_insertion.assets import AssetPaths
    from precision_insertion.axis_jacobian import plan_jacobian_axis_stroke
    from precision_insertion.curobo_compat import install_curobo_planner_compat
    from precision_insertion.end_effector import end_effector_spec
    from precision_insertion.endpoint import _load_mesh
    from precision_insertion.geometry import validate_se3
    from precision_insertion.path_audit import _audit_held_geometry_samples
    from precision_insertion.planner_factory import new_offline_fr3_planner
    from precision_insertion.table_surface import session_support_plane_robot
    from precision_insertion.world import build_held_scene_from_trial

    withdrawal = float(withdrawal_travel_m)
    if not np.isfinite(withdrawal) or withdrawal <= 0.05:
        raise ValueError("withdrawal must pull the 50 mm seated tip fully clear")
    requested_drop_clearance = float(drop_bottom_clearance_m)
    if (not np.isfinite(requested_drop_clearance) or
            requested_drop_clearance <= 0):
        raise ValueError("drop bottom clearance must be positive and finite")
    ctx = _context(
        attempt, current_calibration_path=current_socket_calibration_path)
    spec = ctx["spec"]
    # The standalone recovery command owns an offline planner.  The live
    # pipeline passes its already-warmed session planner here instead, so a
    # successful insertion does not pay for a second CUDA/planner startup.
    if planner is None:
        planner = new_offline_fr3_planner(
            shared_root=ctx["shared_root"], mode=ctx["mode"],
            use_cuda_graph=False)
    install_curobo_planner_compat()
    support_normal, _ = session_support_plane_robot(ctx["calibration"])
    arm_dof = spec.arm_dof
    start = ctx["start"].copy()
    start[arm_dof:] = spec.open_q
    clear_view = start[:arm_dof].copy()
    if spec.robot_arm == "franka":
        FR3_CLEAR_VIEW[:] = clear_view
    attempts = []
    selected = None

    def without_socket(scene: dict) -> dict:
        """Move only the coarse socket proxy away for exact-mesh fallback."""
        result = copy.deepcopy(scene)
        socket = result.get("mesh", {}).get("fixture_socket")
        if not isinstance(socket, dict):
            raise ValueError("extraction fallback needs the socket mesh")
        pose = np.asarray(socket.get("pose"), dtype=np.float64)
        if pose.shape != (7,) or not np.all(np.isfinite(pose)):
            raise ValueError("extraction fallback socket pose is invalid")
        pose[:3] = np.asarray([100.0, 100.0, 100.0])
        socket["pose"] = pose.tolist()
        return result

    def exact_open_hand_clear(pickup, analytic) -> tuple[bool, dict, dict]:
        """Audit the unchanged open-hand approach against full world meshes."""
        pickup_path = _path(pickup.traj, "top-down pickup approach")
        wrist = {"top_down_pickup_approach": [validate_se3(
            planner.fk_wrist(q), name=f"pickup FK[{i}]")
            for i, q in enumerate(pickup_path)]}
        failures, distances, hashes = _audit_held_geometry_samples(
            shared_root=ctx["shared_root"], mode=ctx["mode"],
            calibration=ctx["calibration"], wrist=wrist,
            # Before closing, the key remains fixed in the socket. Ignoring
            # its synthetic hand attachment makes this a hand/world audit.
            T_key_hand=analytic.T_key_hand,
            held_hand_q=spec.open_q,
            minimum_hand_clearance_m=ctx["limits"].minimum_hand_clearance_m,
            ignored_pairs=frozenset({
                ("key", "mesh/fixture_socket"),
                ("key", "cuboid/table"),
            }),
            stop_on_first_failure=True, collision_only_if_clear=True)
        return not failures, distances, hashes

    # The asset fixes contact on the exposed upper section of the seated key.
    # Only D-infinity-equivalent tangent yaws are searched; the normal planner
    # and exact-mesh audit still choose a reachable yaw.
    grasp_asset_path, grasp_asset = load_fixed_top_down_grasp_asset(
        "seated_socket_extraction")
    offset = float(grasp_asset["contact_above_key_center_m"])
    for offset in (offset,):
        for variant in range(UPRIGHT_APPROACH_VARIANTS):
            identifier = ("table", "0", f"{variant:03d}")
            analytic = fixed_robotiq_cylinder_top_down_grasp(
                ctx["seated_key"],
                outward_axis_robot=-ctx["insertion_axis"],
                identifier=identifier,
                role="seated_socket_extraction")
            planner.set_start_state(start)
            pickup = planner.plan(
                ctx["seated_scene"], ctx["mode"].key_object, "v8",
                hand=spec.asset_namespace, skip_done=False, success_only=False,
                candidate_override=analytic.candidate_override(
                    identifier=identifier))
            row = {
                "candidate_id": "/".join(identifier),
                "upright_grasp_above_center_m": offset,
                "grasp_asset_id": grasp_asset["asset_id"],
                "approach_policy": grasp_asset["approach_policy"],
                **_candidate_report(pickup),
            }
            attempts.append(row)
            if not pickup.success or pickup.traj is None:
                # Preserve the normal AutoDex plan. The fallback is limited
                # to the commissioned 30 mm extraction grasp when the coarse
                # socket proxy is the only reported rejection; the resulting
                # path is checked against the original exact socket mesh.
                conservative_socket_rejection = (
                    row.get("n_world_collision") in (1, True) or
                    "jacobian_start_robot_collision" in
                    (row.get("jacobian_lift_failures") or {}))
                if (offset > 0.035 or not conservative_socket_rejection):
                    row["status"] = "pickup_preflight_failed"
                    continue
                planner.set_start_state(start)
                exact_pickup = planner.plan(
                    without_socket(ctx["seated_scene"]),
                    ctx["mode"].key_object, "v8",
                    hand=spec.asset_namespace, skip_done=False,
                    success_only=False,
                    candidate_override=analytic.candidate_override(
                        identifier=identifier))
                row["exact_mesh_fallback_pickup"] = _candidate_report(
                    exact_pickup)
                if not exact_pickup.success or exact_pickup.traj is None:
                    row["status"] = "pickup_preflight_failed"
                    continue
                exact_clear, exact_distances, exact_hashes = (
                    exact_open_hand_clear(exact_pickup, analytic))
                row["exact_mesh_fallback_clear"] = exact_clear
                row["exact_mesh_fallback_minimum_distances_m"] = (
                    exact_distances)
                if not exact_clear:
                    row["status"] = "pickup_exact_geometry_failed"
                    continue
                row["exact_mesh_fallback_source_hashes"] = exact_hashes
                pickup = exact_pickup

            grasp_start = _path(pickup.traj, "top-down pickup approach")[-1]
            grasp_start[arm_dof:] = analytic.grasp_q
            wrist_start = validate_se3(
                planner.fk_wrist(grasp_start), name="seated extraction wrist")
            wrist_end = wrist_start.copy()
            wrist_end[:3, 3] -= withdrawal * ctx["insertion_axis"]
            stroke = plan_jacobian_axis_stroke(
                planner, grasp_start, wrist_start, wrist_end,
                axis_robot=-ctx["insertion_axis"],
                scene_cfg=ctx["seated_scene"],
                expected_travel_m=withdrawal, step_m=.001)
            if not stroke.success and offset <= 0.035:
                # Keep the existing socket-axis motion. Only replace the
                # coarse proxy screen; the complete held path is audited
                # immediately below against the original socket mesh.
                stroke = plan_jacobian_axis_stroke(
                    planner, grasp_start, wrist_start, wrist_end,
                    axis_robot=-ctx["insertion_axis"],
                    scene_cfg=without_socket(ctx["seated_scene"]),
                    expected_travel_m=withdrawal, step_m=.001)
                row["exact_mesh_fallback_withdrawal"] = bool(stroke.success)
            row["withdrawal_success"] = bool(stroke.success)
            row["withdrawal_failure_code"] = stroke.failure_code
            if not stroke.success or stroke.trajectory is None:
                row["status"] = "axis_withdrawal_failed"
                continue
            axis_path = _path(stroke.trajectory, "socket-axis withdrawal")
            wrist = {
                "socket_axis_withdrawal": [validate_se3(
                    planner.fk_wrist(q), name=f"withdrawal FK[{i}]")
                    for i, q in enumerate(axis_path)]
            }
            failures, distances, hashes = _audit_held_geometry_samples(
                shared_root=ctx["shared_root"], mode=ctx["mode"],
                calibration=ctx["calibration"], wrist=wrist,
                T_key_hand=analytic.T_key_hand,
                held_hand_q=analytic.grasp_q,
                minimum_hand_clearance_m=ctx["limits"].minimum_hand_clearance_m,
                # The key is intentionally inside the socket throughout this
                # monotonic, axis-preserving extraction primitive.  Audit the
                # Robotiq against the socket and every body against the table;
                # do not reinterpret nominal key-in-bore occupancy as a
                # collision.  The key/socket pair is restored for transfer.
                ignored_pairs=frozenset({
                    ("key", "mesh/fixture_socket"),
                    # With a live socket pose, the socket base can sit a few
                    # millimetres below the conservative table cuboid. The
                    # key is inside that socket during the monotonic upward
                    # extraction and is not a free table collision body.
                    ("key", "cuboid/table"),
                }),
                stop_on_first_failure=True, collision_only_if_clear=True)
            row["withdrawal_geometry_failure"] = (
                None if not failures else failures[0])
            if failures:
                row["status"] = "withdrawal_geometry_failed"
                continue

            # Reset uses the experiment's established drop policy: carry the
            # extracted vertical key above the original tabletop XY, open,
            # and let the next trial freshly perceive its landed pose.  An
            # exact rigid reorientation to the old side-down pose is neither
            # required nor generally reachable with this extraction grasp.
            fixed_scene = build_held_scene_from_trial(
                trial_scene=ctx["seated_scene"],
                calibration=ctx["calibration"])
            current_key = validate_se3(
                planner.fk_wrist(axis_path[-1]) @
                np.linalg.inv(analytic.T_key_hand),
                name="withdrawn key pose")
            drop_key = current_key.copy()
            if drop_xy_robot_m is None:
                drop_key[:2, 3] = ctx["original_key"][:2, 3]
                reset_xy_source = "saved_original_tabletop_key_pose"
            else:
                drop_xy = np.asarray(drop_xy_robot_m, dtype=np.float64)
                if drop_xy.shape != (2,) or not np.isfinite(drop_xy).all():
                    raise ValueError(
                        "drop XY must contain two finite robot-frame metres")
                drop_key[:2, 3] = drop_xy
                reset_xy_source = "explicit_robot_frame_xy"
            key_mesh = _load_mesh(AssetPaths(
                ctx["shared_root"], ctx["mode"]).raw_mesh(
                    ctx["mode"].key_object))
            rotated = key_mesh.vertices @ drop_key[:3, :3].T
            drop_bottom_clearance_m = requested_drop_clearance
            drop_key[2, 3] = (
                table_surface_z(ctx["calibration"].board) +
                drop_bottom_clearance_m - float(rotated[:, 2].min()))
            drop_wrist = validate_se3(
                drop_key @ analytic.T_key_hand, name="reset drop wrist")
            transfer_result = planner.plan_cartesian_pose(
                axis_path[-1], drop_wrist, scene_cfg=fixed_scene,
                include_obj_obstacle=False, return_result=True,
                lock_hand=True)
            row["drop_transfer_success"] = bool(transfer_result.success)
            if (not transfer_result.success or
                    transfer_result.trajectory is None):
                row["status"] = "drop_transfer_unreachable"
                continue
            held_transfer = _path(
                transfer_result.trajectory, "held reset transfer")
            transfer_wrist = {"held_reset_transfer": [validate_se3(
                planner.fk_wrist(q), name=f"held transfer FK[{i}]")
                for i, q in enumerate(held_transfer)]}
            transfer_failures, transfer_distances, transfer_hashes = (
                _audit_held_geometry_samples(
                    shared_root=ctx["shared_root"], mode=ctx["mode"],
                    calibration=ctx["calibration"], wrist=transfer_wrist,
                    T_key_hand=analytic.T_key_hand,
                    held_hand_q=analytic.grasp_q,
                    minimum_hand_clearance_m=(
                        ctx["limits"].minimum_hand_clearance_m),
                    stop_on_first_failure=True,
                    collision_only_if_clear=True))
            row["drop_transfer_geometry_failure"] = (
                None if not transfer_failures else transfer_failures[0])
            if transfer_failures:
                row["status"] = "drop_transfer_geometry_failed"
                continue

            open_start = held_transfer[-1].copy()
            open_start[arm_dof:] = spec.open_q
            open_wrist = validate_se3(
                planner.fk_wrist(open_start), name="opened drop wrist")
            high_wrist = open_wrist.copy()
            high_wrist[:3, 3] += .10 * support_normal
            exit_result = plan_jacobian_axis_stroke(
                planner, open_start, open_wrist, high_wrist,
                axis_robot=support_normal, scene_cfg=fixed_scene,
                expected_travel_m=.10, step_m=.005)
            row["post_release_lift_success"] = bool(exit_result.success)
            row["post_release_lift_failure_code"] = exit_result.failure_code
            if not exit_result.success or exit_result.trajectory is None:
                row["status"] = "post_release_lift_failed"
                continue
            post_release_lift = _path(
                exit_result.trajectory, "post-release lift")
            open_retract = planner.plan_js_to_init(
                fixed_scene, post_release_lift[-1, :arm_dof],
                start_hand_qpos=spec.open_q, goal_arm_qpos=clear_view)
            if open_retract is None:
                row["status"] = "open_retract_failed"
                continue
            open_retract = _path(open_retract, "open retract")
            row["status"] = "selected_complete_plan"
            selected = (identifier, offset, analytic, pickup, axis_path,
                        held_transfer, post_release_lift, open_retract,
                        drop_key, drop_bottom_clearance_m,
                        distances, hashes, transfer_distances,
                        transfer_hashes)
            break
        if selected is not None:
            break
    if selected is None:
        summary = json.dumps(attempts, indent=2, sort_keys=True)
        raise RuntimeError(f"no complete seated-key extraction plan:\n{summary}")

    (identifier, offset, analytic, pickup, axis_path, held_transfer,
     post_release_lift, open_retract, drop_key, drop_bottom_clearance_m,
     distances, hashes, transfer_distances, transfer_hashes) = selected
    arrays = {
        "pickup_approach": _path(pickup.traj, "top-down pickup approach"),
        "axis_withdrawal": axis_path,
        "held_transfer": held_transfer,
        "post_release_lift": post_release_lift,
        "open_retract": open_retract,
    }
    stamp = f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000_000:09d}"
    folder = attempt / f"successful_key_extraction_top_down_plan_{stamp}"
    folder.mkdir(exist_ok=False)
    archive = folder / "paths.npz"
    np.savez_compressed(archive, **arrays)
    report = {
        "schema": SCHEMA,
        "attempt_id": ctx["result"]["episode_id"],
        "candidate_id": "/".join(identifier),
        "upright_grasp_above_center_m": offset,
        "grasp_asset_id": grasp_asset["asset_id"],
        "grasp_asset": {
            "path": str(grasp_asset_path), "sha256": _sha(grasp_asset_path),
        },
        "verification_depth_m": ctx["verification_depth"],
        "seated_depth_m": ctx["seated_depth"],
        "settling_travel_m": ctx["settling"],
        "withdrawal_travel_m": withdrawal,
        "insertion_axis_robot": ctx["insertion_axis"].tolist(),
        "seated_key_pose_robot": ctx["seated_key"].tolist(),
        "original_key_pose_robot": ctx["original_key"].tolist(),
        "drop_key_pose_robot": drop_key.tolist(),
        "drop_xy_source": reset_xy_source,
        "drop_bottom_clearance_m": drop_bottom_clearance_m,
        "T_key_hand": analytic.T_key_hand.tolist(),
        "nominal_grasp_q": analytic.grasp_q.tolist(),
        "attempted_candidates": attempts,
        "withdrawal_geometry": {
            "minimum_distances_m": distances,
            "source_hashes": hashes,
        },
        "drop_transfer_geometry": {
            "minimum_distances_m": transfer_distances,
            "source_hashes": transfer_hashes,
        },
        "reset_policy": (
            "carry_vertical_key_to_original_tabletop_xy_release_from_hover_"
            "then_fresh_perception"),
        "recovery_admission": ctx["recovery_admission"],
        "sample_counts": {name: len(path) for name, path in arrays.items()},
        "paths": {"path": str(archive), "sha256": _sha(archive)},
        "sources": {
            "session_calibration": {"path": str(ctx["calibration_path"]),
                                    "sha256": _sha(ctx["calibration_path"])},
            "source_session_calibration": {
                "path": str(ctx["source_calibration_path"]),
                "sha256": _sha(ctx["source_calibration_path"])},
            "successful_preflight": {"path": str(ctx["preflight_report_path"]),
                                      "sha256": _sha(ctx["preflight_report_path"])},
            "socket_release": {"path": str(ctx["release_path"]),
                               "sha256": _sha(ctx["release_path"])},
            "task_geometry": {"path": str(ctx["geometry_path"]),
                              "sha256": _sha(ctx["geometry_path"])},
        },
        "scope": "complete_offline_plan_not_physical_extraction",
        "robot_ready": False,
    }
    report_path = folder / "report.json"
    _write_new(report_path, report)
    return report_path, arrays


def _execute(attempt: Path, report_path: Path,
             paths: dict[str, np.ndarray], *, speed_scale: float) -> Path:
    from paradex.utils.system import network_info
    from precision_insertion.assets import selected_robot_urdf
    from precision_insertion.franka_completion_checked import (
        completion_checked_franka_class,
    )
    from precision_insertion.mount_geometry import link8_to_hand

    scale = float(speed_scale)
    if not np.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError("speed scale must be in (0, 1]")
    network_info["franka"] = "127.0.0.1"
    executor = completion_checked_franka_class()(
        hand_name="robotiq_2f85",
        ee_to_hand=link8_to_hand(selected_robot_urdf()),
        object_safety_speed_scale=scale)
    output = report_path.parent / "execution.json"
    if output.exists():
        output = report_path.parent / f"execution_{time.time_ns()}.json"
    failure = report_path.parent / f"execution_failure_{time.time_ns()}.json"
    phase = "verify_clear_view"
    grasp_state = None
    try:
        pickup_path = paths["pickup_approach"]
        current = np.asarray(executor.arm.get_data()["qpos"], dtype=float)[:7]
        error = float(np.max(np.abs(current - pickup_path[0, :7])))
        # Use the same 0.04 rad path-end tolerance as the existing
        # completion-checked Franka follower.  A separate 0.02 rad startup
        # gate was stricter than the controller contract and rejected the
        # measured clear-view pose without improving this planned path.
        resume_tail = None
        if error > executor.completion_max_path_error_rad:
            distances = np.linalg.norm(pickup_path[:, :7] - current, axis=1)
            nearest = int(np.argmin(distances))
            nearest_error = float(distances[nearest])
            if nearest_error > .15:
                raise RuntimeError(
                    "FR3 is neither at saved clear view nor the interrupted "
                    f"pickup path (start={error:.6f}, nearest={nearest_error:.6f} rad)")
            open_q = pickup_path[0, 7:].copy()
            bridge_start = np.concatenate([current, open_q])
            bridge_end = pickup_path[nearest].copy()
            bridge_end[7:] = open_q
            bridge = np.linspace(bridge_start, bridge_end, 20)
            resume_tail = np.vstack((bridge, pickup_path[nearest + 1:]))

        def follow(path: np.ndarray, *, hand_q: float | None = None,
                   speed: float = scale) -> None:
            command = path.copy()
            if hand_q is not None:
                command[:, 7] = float(hand_q)
            hand = np.asarray([executor._convert(row[7:]) for row in command])
            executor._follow(command[:, :7], hand_traj=hand, speed=speed)

        executor._holding_object = False
        phase = "pickup_approach"
        if resume_tail is None:
            follow(paths[phase])
        else:
            phase = "pickup_approach_resume_tail"
            follow(resume_tail, speed=.25)
        phase = "close_on_exposed_key"
        grasp_q = np.asarray(executor._close_parallel_gripper(), dtype=float)
        grasp_state = dict(
            getattr(executor, "_last_parallel_grasp_state", None) or {})
        if int(grasp_state.get("object_state", -1)) != 2:
            # Do not infer a held key from the command.  Return along the
            # already checked open-hand pickup path so another lower/rotated
            # plan can be tried without moving the socket or pretending reset
            # succeeded.
            phase = "empty_close_return_to_clear"
            executor._holding_object = False
            executor.release(None, open_to_init=True)
            follow(paths["pickup_approach"][::-1], hand_q=0.0)
            raise RuntimeError(
                "Robotiq closed without key contact during seated extraction "
                f"(object_state={grasp_state.get('object_state')})")
        executor._holding_object = True
        for name in ("axis_withdrawal", "held_transfer"):
            phase = name
            follow(paths[name], hand_q=float(grasp_q[0]))
        phase = "release_above_original_xy"
        executor.release(None, open_to_init=True)
        executor._holding_object = False
        phase = "post_release_lift"
        follow(paths[phase], hand_q=0.0)
        phase = "open_retract"
        follow(paths[phase], hand_q=0.0, speed=.20)
        stopped = executor.stop_and_acknowledge()
        record = {
            "schema": EXECUTION_SCHEMA,
            "status": "motion_complete_visual_reset_unverified",
            "plan": {"path": str(report_path), "sha256": _sha(report_path)},
            "grasp_q": grasp_q.tolist(),
            "grasp_state": grasp_state,
            "speed_scale": scale,
            "stop_acknowledgement": stopped,
            "completed_at_s": time.time(),
        }
        _write_new(output, record)
        return output
    except Exception as exc:
        try:
            stopped = executor.stop_and_acknowledge()
        except Exception as stop_exc:
            stopped = {"acknowledged": False, "error": str(stop_exc)}
        _write_new(failure, {
            "schema": "precision_insertion_seated_key_extraction_failure_v1",
            "phase": phase, "error_type": type(exc).__name__,
            "error": str(exc), "grasp_state": grasp_state,
            "stop_acknowledgement": stopped,
        })
        raise
    finally:
        executor.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("attempt_dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--withdrawal-travel-m", type=float, default=.100)
    parser.add_argument("--speed-scale", type=float, default=.80)
    parser.add_argument(
        "--current-socket-calibration", type=Path,
        help=("optional freshly measured session_calibration.json; the saved "
              "socket-to-key transform is rebased onto this current socket "
              "pose before seated extraction is planned"),
    )
    parser.add_argument(
        "--resume-plan", type=Path,
        help=("execute an already saved extraction report/paths.npz pair "
              "instead of generating a new plan; intended for resuming an "
              "interrupted physical extraction from its exact path"),
    )
    parser.add_argument(
        "--drop-xy-robot-m", type=float, nargs=2, metavar=("X", "Y"),
        help=("release above this robot-frame tabletop XY instead of the "
              "saved episode's original key XY"),
    )
    parser.add_argument(
        "--drop-bottom-clearance-m", type=float, default=.080,
        help=("key-bottom clearance above the measured table at release; "
              "the campaign uses 0.020 m to prevent bounce-out"),
    )
    args = parser.parse_args()
    os.environ.setdefault("PRECISION_END_EFFECTOR", "robotiq_2f85")
    attempt = args.attempt_dir.expanduser().resolve()
    if args.resume_plan is not None:
        report = args.resume_plan.expanduser().resolve()
        if not report.is_file() or report.name != "report.json":
            raise FileNotFoundError(
                "--resume-plan must name an existing report.json")
        archive = report.parent / "paths.npz"
        if not archive.is_file():
            raise FileNotFoundError(archive)
        with np.load(archive) as loaded:
            paths = {name: loaded[name].copy() for name in loaded.files}
        print(f"[seated extraction] resume exact plan: {report}", flush=True)
    else:
        report, paths = _plan(
            attempt, withdrawal_travel_m=args.withdrawal_travel_m,
            drop_xy_robot_m=(None if args.drop_xy_robot_m is None else
                             tuple(args.drop_xy_robot_m)),
            drop_bottom_clearance_m=args.drop_bottom_clearance_m,
            current_socket_calibration_path=args.current_socket_calibration)
        print(f"[seated extraction] complete plan: {report}", flush=True)
    if args.execute:
        output = _execute(
            attempt, report, paths, speed_scale=args.speed_scale)
        print(f"[seated extraction] motion complete: {output}", flush=True)
    else:
        print("[seated extraction] plan-only; pass --execute to move", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
