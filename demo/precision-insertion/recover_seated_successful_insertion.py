#!/usr/bin/env python3
"""Extract a cylindrical key that settled to the bottom of its socket.

The normal insertion grasp cannot be translated farther into the socket: its
Robotiq fingers meet the rim immediately below the 20 mm verification pose.
This recovery therefore plans a new radial grasp on the exposed upper part of
the seated key. The eight cylinder-symmetry-equivalent azimuths are tested by
the normal AutoDex pickup planner. A passing grasp must also admit a rigid
socket-axis withdrawal, a carry to a reset hover above the original tabletop
XY, release, and clear-view retract before any command is sent. The landed
pose is intentionally left to fresh perception in the next trial.

Plan-only is the default. ``--execute`` replays the selected complete bundle.
No VLM/task label is produced by this recovery utility.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


SCHEMA = "precision_insertion_seated_key_radial_extraction_plan_v1"
EXECUTION_SCHEMA = "precision_insertion_seated_key_radial_extraction_execution_v1"

# Extraction-specific 2F-85 geometry.  q=0.60 keeps the commissioned inner
# pads slightly wider than the 30 mm key; q=0.66 represents the contact state.
# The physical close command still runs until measured Robotiq contact.
SEATED_EXTRACTION_PREGRASP_Q_RAD = 0.60
SEATED_EXTRACTION_GRASP_Q_RAD = 0.66


def _top_down_extraction_hand(
    T_robot_key: np.ndarray,
    support_normal: np.ndarray,
    *,
    grasp_above_center_m: float,
    yaw_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return Robotiq base/pregrasp poses above the exposed seated key."""
    key = np.asarray(T_robot_key, dtype=np.float64)
    normal = np.asarray(support_normal, dtype=np.float64)
    normal /= np.linalg.norm(normal)
    tangent = np.asarray([1.0, 0.0, 0.0])
    tangent -= normal * float(np.dot(tangent, normal))
    if np.linalg.norm(tangent) < 1e-8:
        tangent = np.asarray([0.0, 1.0, 0.0])
        tangent -= normal * float(np.dot(tangent, normal))
    tangent /= np.linalg.norm(tangent)
    closing = (np.cos(yaw_rad) * tangent +
               np.sin(yaw_rad) * np.cross(normal, tangent))
    closing /= np.linalg.norm(closing)
    approach = -normal
    lateral = np.cross(approach, closing)
    lateral /= np.linalg.norm(lateral)
    rotation = np.column_stack((closing, lateral, approach))
    if np.linalg.det(rotation) < 0.0:
        raise ValueError("top-down extraction frame is left-handed")
    key_center = key[:3, :3] @ np.asarray([0.0, 0.0, 0.040]) + key[:3, 3]
    grasp_center = key_center + normal * float(grasp_above_center_m)
    hand = np.eye(4, dtype=np.float64)
    hand[:3, :3] = rotation
    hand[:3, 3] = grasp_center - approach * 0.125
    pregrasp = hand.copy()
    pregrasp[:3, 3] -= approach * 0.080
    return hand, pregrasp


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


def _path(value, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if (result.ndim != 2 or result.shape[1] != 8 or len(result) < 2 or
            not np.isfinite(result).all()):
        raise ValueError(f"{name} is not a finite FR3/Robotiq path")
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


def _context(attempt: Path):
    from autodex.utils.robot_config import FR3_CLEAR_VIEW
    from autodex.utils.conversion import cart2se3, se32cart
    from precision_insertion.assets import AssetPaths
    from precision_insertion.calibration import load_session_calibration
    from precision_insertion.config import select_mode
    from precision_insertion.geometry import validate_se3
    from precision_insertion.path_audit import PathAuditLimits
    from precision_insertion.socket_release import verify_socket_release_plan
    from precision_insertion.zerodex_franka_integration import (
        load_zerodex_clear_view,
    )
    from recover_successful_insertion import _assemble

    robot_config = os.environ.get("PRECISION_ROBOT_CONFIG")
    if robot_config:
        FR3_CLEAR_VIEW[:] = load_zerodex_clear_view(Path(robot_config))
    result = json.loads((attempt / "result.json").read_text(encoding="utf-8"))
    if result.get("success") is not True:
        raise ValueError("seated extraction needs a saved successful attempt")
    mode_row = result["mode"]
    mode = select_mode(mode_row["family"], mode_row["gap_mm"])
    if mode.family != "cylinder":
        raise ValueError("seated radial extraction currently needs cylinder mode")
    session_run = Path(result["session_run"]).resolve()
    session_root = session_run.parent
    endpoint_catalog = json.loads(
        (session_root / "endpoint_catalog.json").read_text(encoding="utf-8"))
    shared_root = Path(endpoint_catalog["shared_root"]).resolve()
    calibration_path = session_root / "frozen_session_calibration.json"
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
    inserted_key = validate_se3(
        release["inserted_key_pose_robot"], name="20 mm key pose")
    handoff = json.loads(Path(release["handoff"]["path"]).read_text(
        encoding="utf-8"))
    postlift = json.loads(Path(handoff["postlift_report_path"]).read_text(
        encoding="utf-8"))
    insertion_axis = np.asarray(
        postlift["targets"]["insertion_axis_robot"], dtype=float)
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

    saved_record, saved_paths = _assemble(attempt)
    start = _path(saved_paths["approach_clear_to_preinsert"],
                  "saved clear-view approach")[0]
    limits = PathAuditLimits(**preflight["limits"])
    limits.validate()
    return {
        "result": result, "mode": mode, "shared_root": shared_root,
        "calibration": calibration, "calibration_path": calibration_path,
        "preflight_report_path": preflight_report_path,
        "release_path": release_path, "geometry_path": geometry_path,
        "original_scene": original_scene, "original_key": original_key,
        "seated_scene": seated_scene, "seated_key": seated_key,
        "insertion_axis": insertion_axis, "seated_depth": seated_depth,
        "verification_depth": verification_depth, "settling": settling,
        "start": start, "limits": limits, "saved_record": saved_record,
    }


def _plan(
    attempt: Path, *, withdrawal_travel_m: float, planner=None,
    drop_xy_robot_m: tuple[float, float] | None = None,
    drop_bottom_clearance_m: float = .080,
) -> tuple[Path, dict[str, np.ndarray]]:
    from autodex.utils.robot_config import FR3_CLEAR_VIEW
    from autodex.planner.planner import _to_curobo_world, _without_target_mesh
    from autodex.utils.tabletop_geometry import table_surface_z
    from precision_insertion.analytic_gripper import (
        UPRIGHT_APPROACH_VARIANTS,
        analytic_franka_gripper_grasp_for_candidate,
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
    ctx = _context(attempt)
    spec = end_effector_spec("robotiq_2f85")
    # The standalone recovery command owns an offline planner.  The live
    # pipeline passes its already-warmed session planner here instead, so a
    # successful insertion does not pay for a second CUDA/planner startup.
    if planner is None:
        planner = new_offline_fr3_planner(
            shared_root=ctx["shared_root"], mode=ctx["mode"],
            use_cuda_graph=False)
    install_curobo_planner_compat()
    support_normal, _ = session_support_plane_robot(ctx["calibration"])
    start = ctx["start"].copy()
    start[7:] = spec.open_q
    FR3_CLEAR_VIEW[:] = start[:7]
    attempts = []
    selected = None

    # At the 50 mm seated pose the 80 mm key exposes 30 mm above the 55 mm
    # rim.  Approach from above so the long fingers remain parallel to the key
    # and do not sweep through the socket wall.  Cylinder yaw is immaterial;
    # sample eight wrist yaws only for FR3 reachability.
    # The Robotiq base/TCP is 125 mm behind the nominal key reference, while
    # its long fingertips extend well below that reference.  With the key
    # fully seated, offsets below 65 mm put those fingertip collision bodies
    # through the socket rim.  The 65--75 mm TCP offsets keep every open-hand
    # sphere above the socket while the fingertip pads still overlap the
    # exposed upper 30 mm of key (verified against the commissioned meshes).
    for offset in (0.065, 0.070, 0.075):
        for variant in range(UPRIGHT_APPROACH_VARIANTS):
            identifier = ("table", "0", f"{variant:03d}")
            analytic = analytic_franka_gripper_grasp_for_candidate(
                ctx["seated_key"], table_normal_robot=support_normal,
                identifier=identifier, end_effector=spec.name,
                upright_grasp_above_center_m=offset)
            hand, pregrasp = _top_down_extraction_hand(
                ctx["seated_key"], support_normal,
                grasp_above_center_m=offset,
                yaw_rad=2.0 * np.pi * variant / UPRIGHT_APPROACH_VARIANTS,
            )
            analytic = replace(
                analytic,
                T_robot_hand=hand,
                T_robot_pregrasp=pregrasp,
                T_key_hand=np.linalg.inv(ctx["seated_key"]) @ hand,
                T_key_hand_insertion_gauge=(
                    np.linalg.inv(ctx["seated_key"]) @ hand),
                pregrasp_q=np.asarray(
                    [SEATED_EXTRACTION_PREGRASP_Q_RAD], dtype=np.float64),
                grasp_q=np.asarray(
                    [SEATED_EXTRACTION_GRASP_Q_RAD], dtype=np.float64),
            )
            # Keep the target key in the normal collision world while moving
            # from clear view to an 80 mm top-down pregrasp.  At pregrasp,
            # partially close the fingers while still clear of the key, then
            # follow a direct support-normal descent in the frozen socket/table
            # world with only the intentional target contact excluded.
            pregrasp_result = planner.plan_cartesian_pose(
                start, analytic.T_robot_pregrasp,
                scene_cfg=ctx["seated_scene"],
                include_obj_obstacle=True, return_result=True,
                lock_hand=True)
            row = {
                "candidate_id": "/".join(identifier),
                "upright_grasp_above_center_m": offset,
                "pregrasp_success": bool(pregrasp_result.success),
            }
            attempts.append(row)
            if (not pregrasp_result.success or
                    pregrasp_result.trajectory is None):
                row["status"] = "pregrasp_plan_failed"
                continue
            pregrasp_path = _path(
                pregrasp_result.trajectory, "top-down pregrasp")
            close_count = 16
            partial_close = np.repeat(
                pregrasp_path[-1][None, :], close_count, axis=0)
            partial_close[:, 7] = np.linspace(
                float(pregrasp_path[-1, 7]),
                SEATED_EXTRACTION_PREGRASP_Q_RAD, close_count)
            close_wrist = np.repeat(
                planner.fk_wrist(pregrasp_path[-1])[None, ...],
                close_count, axis=0)
            fixed_world = _without_target_mesh(
                _to_curobo_world(ctx["seated_scene"]))
            close_collision, close_world, close_self = planner._check_collision(
                fixed_world, close_wrist, partial_close[:, 7:],
                return_components=True)
            row["partial_close_world_collision"] = int(
                np.count_nonzero(close_world))
            row["partial_close_self_collision"] = int(
                np.count_nonzero(close_self))
            if np.any(close_collision):
                row["status"] = "partial_close_collision"
                continue

            descent_start = partial_close[-1].copy()
            descent_wrist_start = validate_se3(
                planner.fk_wrist(descent_start),
                name="top-down descent wrist start")
            descent_wrist_end = descent_wrist_start.copy()
            descent_wrist_end[:3, 3] -= .080 * support_normal
            descent = plan_jacobian_axis_stroke(
                planner, descent_start, descent_wrist_start,
                descent_wrist_end, axis_robot=-support_normal,
                scene_cfg=ctx["seated_scene"],
                expected_travel_m=.080, step_m=.002)
            row["top_down_descent_success"] = bool(descent.success)
            row["top_down_descent_failure_code"] = descent.failure_code
            if not descent.success or descent.trajectory is None:
                row["status"] = "top_down_descent_failed"
                continue
            descent_path = _path(
                descent.trajectory, "top-down key approach")
            pickup_path = np.vstack((
                pregrasp_path, partial_close[1:], descent_path[1:]))
            actual_hand = validate_se3(
                planner.fk_wrist(descent_path[-1]),
                name="top-down extraction hand")
            actual_key_hand = np.linalg.inv(ctx["seated_key"]) @ actual_hand
            analytic = replace(
                analytic, T_robot_hand=actual_hand,
                T_key_hand=actual_key_hand,
                T_key_hand_insertion_gauge=actual_key_hand)
            row["pickup_success"] = True

            grasp_start = descent_path[-1].copy()
            grasp_start[7:] = analytic.grasp_q
            wrist_start = validate_se3(
                planner.fk_wrist(grasp_start), name="seated extraction wrist")
            wrist_end = wrist_start.copy()
            wrist_end[:3, 3] -= withdrawal * ctx["insertion_axis"]
            stroke = plan_jacobian_axis_stroke(
                planner, grasp_start, wrist_start, wrist_end,
                axis_robot=-ctx["insertion_axis"],
                scene_cfg=ctx["seated_scene"],
                expected_travel_m=withdrawal, step_m=.001)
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
                ignored_pairs=frozenset({("key", "mesh/fixture_socket")}),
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
            open_start[7:] = spec.open_q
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
                fixed_scene, post_release_lift[-1, :7],
                start_hand_qpos=spec.open_q, goal_arm_qpos=start[:7])
            if open_retract is None:
                row["status"] = "open_retract_failed"
                continue
            open_retract = _path(open_retract, "open retract")
            row["status"] = "selected_complete_plan"
            selected = (identifier, offset, analytic, pickup_path, axis_path,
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

    (identifier, offset, analytic, pickup_path, axis_path, held_transfer,
     post_release_lift, open_retract, drop_key, drop_bottom_clearance_m,
     distances, hashes, transfer_distances, transfer_hashes) = selected
    arrays = {
        "pickup_approach": _path(pickup_path, "top-down pickup approach"),
        "axis_withdrawal": axis_path,
        "held_transfer": held_transfer,
        "post_release_lift": post_release_lift,
        "open_retract": open_retract,
    }
    stamp = f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000_000:09d}"
    folder = attempt / f"successful_key_extraction_upright_plan_{stamp}"
    folder.mkdir(exist_ok=False)
    archive = folder / "paths.npz"
    np.savez_compressed(archive, **arrays)
    report = {
        "schema": SCHEMA,
        "attempt_id": ctx["result"]["episode_id"],
        "candidate_id": "/".join(identifier),
        "upright_grasp_above_center_m": offset,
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
        "sample_counts": {name: len(path) for name, path in arrays.items()},
        "paths": {"path": str(archive), "sha256": _sha(archive)},
        "sources": {
            "session_calibration": {"path": str(ctx["calibration_path"]),
                                    "sha256": _sha(ctx["calibration_path"])},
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
        for name in ("post_release_lift", "open_retract"):
            phase = name
            follow(paths[name], hand_q=0.0)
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
    parser.add_argument("--withdrawal-travel-m", type=float, default=.060)
    parser.add_argument("--speed-scale", type=float, default=.80)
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
            drop_bottom_clearance_m=args.drop_bottom_clearance_m)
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
