#!/usr/bin/env python3
"""Plan or execute relocation of the loose cylindrical socket.

The source pose comes from a fresh socket-only capture. The destination is
one reviewed socket pose from an earlier episode. The utility treats the
socket as the manipulated object: it plans pickup/lift with the stock AutoDex
v8 planner, preserves the selected socket-to-wrist relation during transfer,
places from 10 cm above a configurable release height (20 mm by default),
opens the gripper so the flanged socket settles onto the table, and retracts.

Planning is the default. Robot commands require both ``--execute`` and the
explicit confirmation token printed by ``--help``.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from precision_insertion.config import select_mode
from precision_insertion.end_effector import end_effector_spec
from precision_insertion.planner_factory import new_offline_fr3_planner


PLACE_VERTICAL_TRAVEL_M = 0.10
DEFAULT_RELEASE_HEIGHT_M = 0.020
MOTION_CONFIRMATION = "RELOCATE_SOCKET"


@dataclass(frozen=True)
class RelocationPlan:
    pickup: Any
    placement_wrist: np.ndarray
    preplace_wrist: np.ndarray
    transfer: np.ndarray
    descend: np.ndarray
    post_release_lift: np.ndarray
    retract: np.ndarray
    held_scene: dict
    held_socket_pose: np.ndarray
    commanded_socket_pose: np.ndarray
    placed_scene: dict


def _load_pose(path: Path) -> tuple[np.ndarray, dict]:
    payload = json.loads(path.read_text())
    pose = np.asarray(payload["socket_pose_robot"], dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError(f"invalid socket pose in {path}")
    if not np.allclose(pose[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError(f"socket pose is not SE(3) in {path}")
    return pose, payload


def _pose7(transform: np.ndarray) -> list[float]:
    xyzw = Rotation.from_matrix(transform[:3, :3]).as_quat()
    return [*transform[:3, 3].tolist(),
            float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2])]


def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-10:
        raise ValueError("cannot normalize a zero/non-finite vector")
    return vector / norm


def _mode_from_payload(payload: dict):
    mode_payload = payload["mode"]
    mode = select_mode(mode_payload["family"], float(mode_payload["gap_mm"]))
    if (mode.key_object != mode_payload["key_object"] or
            mode.socket_object != mode_payload["socket_object"]):
        raise ValueError("saved calibration object IDs do not match TaskMode")
    return mode


def _validate_pair(current_payload: dict, target_payload: dict) -> None:
    current_mode = _mode_from_payload(current_payload)
    target_mode = _mode_from_payload(target_payload)
    if (current_mode.family != "cylinder" or
            current_mode.socket_object != target_mode.socket_object):
        raise ValueError("socket relocation needs two calibrations of one cylinder socket")
    current_mesh = Path(current_payload["socket_collision_mesh"]).resolve()
    target_mesh = Path(target_payload["socket_collision_mesh"]).resolve()
    if current_mesh != target_mesh:
        raise ValueError("source and destination calibrations use different socket meshes")
    if not current_mesh.is_file():
        raise FileNotFoundError(current_mesh)


def _scene(payload: dict, socket_pose: np.ndarray) -> dict:
    return {
        "cuboid": payload["collision_scene"]["cuboid"],
        "mesh": {"target": {
            "file_path": payload["socket_collision_mesh"],
            "pose": _pose7(socket_pose),
        }},
    }


def _support_aligned_socket_pose(socket_pose: np.ndarray, payload: dict) -> np.ndarray:
    """Project a measured socket pose onto the table without changing XY/R.

    A small measured tilt makes one flange edge lower than the socket-frame
    origin.  Reusing the raw frame origin as the placement height therefore
    places the collision mesh below the table.  The physical placement target
    is the unique world-Z translation that puts the lowest transformed mesh
    vertex on the collision table top.
    """
    import trimesh

    table = payload["collision_scene"]["cuboid"]["table"]
    table_top = float(table["pose"][2] + table["dims"][2] / 2.0)
    mesh = trimesh.load(payload["socket_collision_mesh"], force="mesh", process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError("socket collision mesh has no vertices")
    transformed_z = vertices @ socket_pose[2, :3] + socket_pose[2, 3]
    aligned = np.asarray(socket_pose, dtype=np.float64).copy()
    aligned[2, 3] += table_top - float(np.min(transformed_z))
    return aligned


def _socket_grasp_candidates(
    socket_pose: np.ndarray, table_normal: np.ndarray,
) -> tuple:
    """Top-down radial pinches of the socket's 50 mm upper tube.

    The 120 mm base flange cannot fit in a 2F-85. The wrist therefore
    approaches along the measured table normal while the fingers close across
    the upper tube. Three contact heights keep the fingers above the flange;
    eight yaw samples are task-equivalent under cylinder symmetry but expose
    different Franka IK solutions.
    """
    normal = _unit(table_normal)
    close_axis0 = socket_pose[:3, 0].copy()
    close_axis0 -= normal * float(np.dot(close_axis0, normal))
    if np.linalg.norm(close_axis0) < 1e-8:
        close_axis0 = np.asarray([1.0, 0.0, 0.0])
        close_axis0 -= normal * float(np.dot(close_axis0, normal))
    close_axis0 = _unit(close_axis0)
    hand_z = -normal

    wrists = []
    scene_info = []
    for height_mm in (50, 52, 55):
        center = (
            socket_pose[:3, :3] @ np.asarray([0.0, 0.0, height_mm / 1000.0]) +
            socket_pose[:3, 3])
        for variant, azimuth in enumerate(
                np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)):
            local_x = _unit(
                np.cos(azimuth) * close_axis0 +
                np.sin(azimuth) * np.cross(normal, close_axis0))
            local_y = _unit(np.cross(hand_z, local_x))
            local_x = _unit(np.cross(local_y, hand_z))
            rotation = np.column_stack((local_x, local_y, hand_z))
            wrist = np.eye(4, dtype=np.float64)
            wrist[:3, :3] = rotation
            wrist[:3, 3] = center - hand_z * 0.125
            wrists.append(wrist)
            scene_info.append((
                "socket_relocation", f"top_h{height_mm:02d}mm", f"{variant:03d}"))

    count = len(wrists)
    pregrasp = np.zeros((count, 1), dtype=np.float32)
    # Nominal closure for the 50 mm tube. Live execution closes until contact;
    # this value supplies the planner's held-object collision geometry.
    grasp = np.full((count, 1), 0.32, dtype=np.float32)
    return np.stack(wrists), pregrasp, grasp, scene_info, [q.copy() for q in pregrasp]


def _select_grasp_candidate(candidate_override: tuple, *,
                            height_mm: int | None,
                            variant: int | None) -> tuple:
    """Restrict a measured release-bias run to its calibrated grasp axis."""
    if height_mm is None and variant is None:
        return candidate_override
    if height_mm is None or variant is None:
        raise ValueError("grasp height and variant must be specified together")
    wrists, pregrasp, grasp, scene_info, openpose = candidate_override
    token = ("socket_relocation", f"top_h{int(height_mm):02d}mm",
             f"{int(variant):03d}")
    matches = [idx for idx, info in enumerate(scene_info)
               if tuple(info) == token]
    if len(matches) != 1:
        raise ValueError(f"unknown socket relocation grasp candidate: {token}")
    idx = matches[0]
    return (
        wrists[idx:idx + 1],
        pregrasp[idx:idx + 1],
        grasp[idx:idx + 1],
        [scene_info[idx]],
        [openpose[idx]],
    )


def _placement_wrist(current_socket: np.ndarray, target_socket: np.ndarray,
                     pickup_wrist: np.ndarray) -> np.ndarray:
    """Preserve the selected socket-to-wrist rigid relation at destination."""
    return target_socket @ np.linalg.inv(current_socket) @ pickup_wrist


def _raised_release_target(
        resting_target: np.ndarray, table_normal: np.ndarray,
        release_height_m: float) -> np.ndarray:
    height = float(release_height_m)
    if not np.isfinite(height) or height < 0.0:
        raise ValueError("release height must be finite and non-negative")
    target = np.asarray(resting_target, dtype=np.float64).copy()
    target[:3, 3] += _unit(table_normal) * height
    return target


def _release_bias_relations(
    current_socket: np.ndarray, target_socket: np.ndarray,
    pickup_wrist: np.ndarray, release_jaw_bias_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compensate repeatable release error along the selected jaw axis.

    The calibration move measures the released socket at target - d*x, where x
    is Robotiq's closing axis at placement. We do not rewrite the physical
    socket-to-wrist relation: the held collision object remains at the measured
    pickup pose. Instead, the commanded release wrist and released-object
    collision scene are shifted by +d*x. This keeps pickup/lift collision
    modeling honest. Zero recovers the uncalibrated path exactly.
    """
    bias = float(release_jaw_bias_m)
    if not np.isfinite(bias):
        raise ValueError("release jaw-axis bias must be finite")
    held_socket = np.asarray(current_socket, dtype=np.float64).copy()
    placement = _placement_wrist(current_socket, target_socket, pickup_wrist)
    placement[:3, 3] += placement[:3, 0] * bias
    commanded_socket = (
        placement @ np.linalg.inv(pickup_wrist) @ current_socket)
    return held_socket, placement, commanded_socket

def _trajectory(result: Any, label: str) -> np.ndarray:
    traj = getattr(result, "trajectory", None)
    if not bool(getattr(result, "success", False)) or traj is None:
        detail = (getattr(result, "failure_stage", None) or
                  getattr(result, "failure_detail", None) or
                  getattr(result, "failure_code", None) or "infeasible")
        raise RuntimeError(f"{label} preflight failed: {detail}")
    return np.asarray(traj, dtype=np.float32)


def _plan_chain(*, planner, start: np.ndarray, scene: dict,
                current: np.ndarray, target: np.ndarray,
                normal: np.ndarray, mode, spec,
                release_jaw_bias_m: float = 0.0,
                release_height_m: float = DEFAULT_RELEASE_HEIGHT_M,
                grasp_height_mm: int | None = None,
                grasp_variant: int | None = None) -> RelocationPlan:
    planner.set_start_state(start)
    candidate_override = _select_grasp_candidate(
        _socket_grasp_candidates(current, normal),
        height_mm=grasp_height_mm, variant=grasp_variant)
    pickup = planner.plan(
        scene, mode.socket_object, "v8", hand=spec.asset_namespace,
        skip_done=False, success_only=False,
        candidate_override=candidate_override)
    if not pickup.success or pickup.lift_preflight is None:
        raise RuntimeError("no top-down socket grasp passed pickup and held-object lift preflight")

    raised_target = _raised_release_target(
        target, normal, release_height_m)
    held_socket, placement, commanded_socket = _release_bias_relations(
        current, raised_target, pickup.wrist_se3, release_jaw_bias_m)
    held_scene = {
        "cuboid": scene["cuboid"],
        "mesh": {"target": {
            "file_path": scene["mesh"]["target"]["file_path"],
            "pose": _pose7(held_socket),
        }},
    }
    preplace = placement.copy()
    preplace[2, 3] += PLACE_VERTICAL_TRAVEL_M
    carried_start = np.asarray(pickup.lift_preflight.traj[-1], dtype=np.float32)
    transfer_result = planner.plan_cartesian_pose(
        carried_start, preplace, scene_cfg=scene, include_obj_obstacle=False,
        return_result=True, lock_hand=True,
        timing_phase="socket_relocation_preflight")
    transfer = _trajectory(transfer_result, "held socket transfer")

    T_socket_in_wrist = np.linalg.inv(pickup.wrist_se3) @ held_socket
    socket_at_high = planner.fk_wrist(transfer[-1]) @ T_socket_in_wrist
    descend_result = planner.plan_vertical_stroke(
        transfer[-1], preplace, placement,
        expected_travel_m=PLACE_VERTICAL_TRAVEL_M,
        travel_tolerance_m=1e-5, scene_cfg=scene,
        include_obj_obstacle=False, label="socket relocation descent",
        attached_object_pose_at_start=socket_at_high,
        timing_phase="socket_relocation_preflight", return_result=True)
    descend = _trajectory(descend_result, "socket placement descent")

    placed_scene = {
        "cuboid": scene["cuboid"],
        "mesh": {"target": {
            "file_path": scene["mesh"]["target"]["file_path"],
            "pose": _pose7(commanded_socket),
        }},
    }
    post_start = np.asarray(descend[-1], dtype=np.float32).copy()
    post_start[7:] = spec.open_q.astype(np.float32)
    post_result = planner.plan_vertical_stroke(
        post_start, placement, preplace,
        expected_travel_m=PLACE_VERTICAL_TRAVEL_M,
        travel_tolerance_m=1e-5, scene_cfg=placed_scene,
        include_obj_obstacle=True, label="post-release socket lift",
        timing_phase="socket_relocation_preflight", return_result=True)
    post_lift = _trajectory(post_result, "post-release lift")
    retract = planner.plan_js_to_init(
        placed_scene, post_lift[-1, :7], start_hand_qpos=spec.open_q)
    if retract is None:
        raise RuntimeError("post-release retract preflight failed")

    return RelocationPlan(
        pickup=pickup, placement_wrist=placement,
        preplace_wrist=preplace, transfer=transfer, descend=descend,
        post_release_lift=post_lift, retract=np.asarray(retract),
        held_scene=held_scene, held_socket_pose=held_socket,
        commanded_socket_pose=commanded_socket,
        placed_scene=placed_scene)


def _executor(robot_config: Path):
    # Import/construct only after the CUDA planner is ready. Constructing the
    # executor connects to the live Franka daemon and capture4 Robotiq service.
    # Match the commissioned ZeroDex integration process-locally: ParaDex's
    # shared network.json still points at an older 172.16.0.2 controller.
    from autodex.utils.robot_config import FR3_CLEAR_VIEW
    from paradex.utils.system import network_info
    from precision_insertion.assets import selected_robot_urdf
    from precision_insertion.franka_completion_checked import completion_checked_franka_class
    from precision_insertion.franka_core import object_motion_speed_scale
    from precision_insertion.mount_geometry import link8_to_hand
    from precision_insertion.zerodex_franka_integration import (
        LOCAL_DAEMON_HOST, ZERODEX_STREAM_ENDPOINT_TOLERANCE_RAD,
        load_zerodex_clear_view,
    )

    previous_host = network_info["franka"]
    previous_clear_view = FR3_CLEAR_VIEW.copy()
    network_info["franka"] = LOCAL_DAEMON_HOST
    FR3_CLEAR_VIEW[:] = load_zerodex_clear_view(robot_config)
    try:
        urdf = selected_robot_urdf()
        executor = completion_checked_franka_class()(
            hand_name="robotiq_2f85", ee_to_hand=link8_to_hand(urdf),
            object_safety_speed_scale=object_motion_speed_scale())
        executor.streaming_clear_view_home = True
        executor.clear_view_stream_speed = float(os.environ.get(
            "PRECISION_CLEAR_VIEW_STREAM_SPEED", "0.2"))
        executor.follow_tol = ZERODEX_STREAM_ENDPOINT_TOLERANCE_RAD
    except BaseException:
        network_info["franka"] = previous_host
        FR3_CLEAR_VIEW[:] = previous_clear_view
        raise

    def restore() -> None:
        network_info["franka"] = previous_host
        FR3_CLEAR_VIEW[:] = previous_clear_view

    return executor, restore


def _save_plan(path: Path, plan: RelocationPlan) -> None:
    np.savez_compressed(
        path,
        pickup=np.asarray(plan.pickup.traj),
        lift=np.asarray(plan.pickup.lift_preflight.traj),
        transfer=plan.transfer, descend=plan.descend,
        post_release_lift=plan.post_release_lift,
        retract=plan.retract,
        wrist_se3=np.asarray(plan.pickup.wrist_se3),
        placement_wrist=plan.placement_wrist,
        preplace_wrist=plan.preplace_wrist,
        pregrasp=np.asarray(plan.pickup.pregrasp_pose),
        grasp=np.asarray(plan.pickup.grasp_pose))


def _load_held_recovery_plan(path: Path) -> SimpleNamespace:
    with np.load(path) as payload:
        return SimpleNamespace(
            success=True,
            wrist_se3=np.asarray(payload["wrist_se3"], dtype=np.float64),
            pregrasp_pose=np.asarray(payload["pregrasp"], dtype=np.float64),
            grasp_pose=np.asarray(payload["grasp"], dtype=np.float64),
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current-calibration", type=Path, required=True)
    parser.add_argument("--target-calibration", type=Path, required=True)
    parser.add_argument(
        "--start-q", nargs=8, type=float,
        help="plan-only FR3+Robotiq start state; live execution reads it from feedback")
    parser.add_argument("--shared-root", type=Path, required=True)
    parser.add_argument(
        "--robot-config", type=Path,
        default=(Path(os.environ["PRECISION_ROBOT_CONFIG"])
                 if os.environ.get("PRECISION_ROBOT_CONFIG") else None),
        help="ZeroDex franka_runtime.json; required with --execute")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--recover-held-contact-from-plan", type=Path,
        help=("open a socket left held after early contact, then plan and "
              "execute vertical clearance plus clear-view retract"))
    parser.add_argument(
        "--release-height-mm", type=float,
        default=DEFAULT_RELEASE_HEIGHT_M * 1000.0,
        help=("open above the supported target and let the socket settle; "
              "default: 20 mm"))
    parser.add_argument(
        "--release-jaw-bias-mm", type=float, default=0.0,
        help=("repeatable released-socket error toward Robotiq local -X; "
              "the commanded release is shifted by +X to compensate"))
    parser.add_argument(
        "--grasp-height-mm", type=int, choices=(50, 52, 55),
        help="restrict execution to the grasp height used to measure release bias")
    parser.add_argument(
        "--grasp-variant", type=int, choices=range(8),
        help="restrict execution to the symmetry sample used to measure release bias")
    parser.add_argument("--verbose-planning", action="store_true")
    parser.add_argument(
        "--motion-confirmation", default="",
        help=f"required with --execute: {MOTION_CONFIRMATION}")
    args = parser.parse_args()

    current, current_payload = _load_pose(args.current_calibration)
    target, target_payload = _load_pose(args.target_calibration)
    _validate_pair(current_payload, target_payload)
    mode = _mode_from_payload(current_payload)
    spec = end_effector_spec("robotiq_2f85")
    current_on_support = _support_aligned_socket_pose(current, current_payload)
    target_on_support = _support_aligned_socket_pose(target, current_payload)
    scene = _scene(current_payload, current_on_support)
    normal = np.asarray(
        current_payload["support_surface"]["normal_robot"], dtype=np.float64)

    planner = new_offline_fr3_planner(
        shared_root=args.shared_root, mode=mode, use_cuda_graph=False)
    planner.set_verbose_planning(args.verbose_planning)
    executor = None
    restore_executor_runtime = None
    execution: dict[str, Any] | None = None
    try:
        if args.execute:
            if args.motion_confirmation != MOTION_CONFIRMATION:
                raise ValueError(
                    f"--execute requires --motion-confirmation {MOTION_CONFIRMATION}")
            if args.robot_config is None:
                raise ValueError("--execute requires --robot-config")
            executor, restore_executor_runtime = _executor(args.robot_config)
            executor.set_speed_profile_planner(planner)
            arm_q = np.asarray(executor.get_arm_qpos(), dtype=np.float64)
            hand_q, hand_source = executor.get_hand_qpos()
            start = np.concatenate([arm_q[:7], np.asarray(hand_q, dtype=np.float64)])
        else:
            if args.start_q is None:
                raise ValueError("plan-only mode requires --start-q with 8 values")
            start = np.asarray(args.start_q, dtype=np.float64)
            hand_source = "command_line"
        if start.shape != (spec.full_dof,) or not np.isfinite(start).all():
            raise ValueError("start-q must be a finite FR3+Robotiq 8-vector")

        if args.recover_held_contact_from_plan is not None:
            if executor is None:
                raise ValueError("held-contact recovery requires --execute")
            recovery_plan = _load_held_recovery_plan(
                args.recover_held_contact_from_plan)
            planner.set_start_state(start)
            planner.warmup(scene, warmup_js_trajopt=False)
            executor.release(recovery_plan)
            recovery = executor.reset(
                recovery_plan, planner, scene)
            report = {
                "schema": "precision_socket_relocation_recovery_v1",
                "status": "recovered",
                "source_plan": str(
                    args.recover_held_contact_from_plan.resolve()),
                "current_calibration": str(
                    args.current_calibration.resolve()),
                "release": "robotiq_open",
                "reset": recovery,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report, indent=2))
            return 0

        plan = _plan_chain(
            planner=planner, start=start, scene=scene,
            current=current_on_support, target=target_on_support, normal=normal,
            mode=mode, spec=spec,
            release_jaw_bias_m=args.release_jaw_bias_mm / 1000.0,
            release_height_m=args.release_height_mm / 1000.0,
            grasp_height_mm=args.grasp_height_mm,
            grasp_variant=args.grasp_variant)

        if executor is not None:
            measured_grasp_q = executor.execute(
                plan.pickup, planner=planner, scene_cfg=scene,
                start_from_current=True)
            if measured_grasp_q is None:
                raise RuntimeError("socket pickup did not return a measured grasp state")
            place_info = executor.place(
                plan.pickup, planner=planner, scene_cfg=plan.held_scene,
                placement_wrist=plan.placement_wrist)
            execution = {
                "measured_grasp_q": np.asarray(measured_grasp_q).tolist(),
                "place": place_info,
            }
            if bool(place_info.get("released", False)):
                execution["reset"] = executor.reset(
                    plan.pickup, planner, plan.placed_scene)
            elif (bool(place_info.get("stopped_on_contact", False)) and
                  float(place_info.get("target", 0.0)) -
                  float(place_info.get("descended", 0.0)) > 0.005):
                executor.release(plan.pickup)
                execution["early_contact_recovery"] = executor.reset(
                    plan.pickup, planner, plan.held_scene)

        report = {
            "schema": "precision_socket_relocation_plan_v2",
            "status": "executed" if execution is not None else "preflight_passed",
            "current_calibration": str(args.current_calibration.resolve()),
            "target_calibration": str(args.target_calibration.resolve()),
            "current_socket_pose_robot": current.tolist(),
            "planned_supported_current_socket_pose_robot": current_on_support.tolist(),
            "current_support_height_adjustment_m": float(
                current_on_support[2, 3] - current[2, 3]),
            "target_socket_pose_robot": target.tolist(),
            "planned_supported_socket_pose_robot": target_on_support.tolist(),
            "support_height_adjustment_m": float(
                target_on_support[2, 3] - target[2, 3]),
            "release_height_m": args.release_height_mm / 1000.0,
            "release_jaw_bias_m": args.release_jaw_bias_mm / 1000.0,
            "modeled_held_socket_pose_robot": plan.held_socket_pose.tolist(),
            "commanded_release_socket_pose_robot": (
                plan.commanded_socket_pose.tolist()),
            "expected_settled_socket_pose_robot": target_on_support.tolist(),
            "requested_translation_robot_m": (
                target_on_support[:3, 3] - current_on_support[:3, 3]).tolist(),
            "grasp_symmetry_samples": 8,
            "grasp_height_samples_mm": [50, 52, 55],
            "requested_grasp_calibration": {
                "height_mm": args.grasp_height_mm,
                "variant": args.grasp_variant,
            },
            "selected_scene_info": list(plan.pickup.scene_info),
            "start_q_source": hand_source,
            "start_q": start.tolist(),
            "waypoints": {
                "pickup": int(len(plan.pickup.traj)),
                "lift": int(len(plan.pickup.lift_preflight.traj)),
                "transfer": int(len(plan.transfer)),
                "descent": int(len(plan.descend)),
                "post_release_lift": int(len(plan.post_release_lift)),
                "retract": int(len(plan.retract)),
            },
            "pickup_timing": plan.pickup.timing,
            "execution": execution,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        _save_plan(args.output.with_suffix(".npz"), plan)
        print(json.dumps(report, indent=2))
        return 0
    finally:
        if executor is not None:
            executor.shutdown()
        if restore_executor_runtime is not None:
            restore_executor_runtime()


if __name__ == "__main__":
    raise SystemExit(main())
