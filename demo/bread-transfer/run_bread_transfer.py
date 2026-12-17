#!/usr/bin/env python3
"""Plan or execute one full-SE(3) bread transfer between measured holders.

Planning is the default. Robot motion requires both --execute and the explicit
MOVE_BREAD confirmation token. Nominal trajectories are preflighted before
the first command. In online-correction mode, the final correction, descent,
and retreat are planned from the observed state while the robot is stopped at
preplacement. The source extraction follows the local CAD axis of the
independently measured source-holder pose, while placement follows the
independently measured target-holder axis;
neither stroke is tied to robot/world Z.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from bread_transfer.planning import (
    new_bread_planner, plan_bread_transfer, plan_preplacement_correction,
    plan_target_axis_descent, plan_target_axis_retreat,
)
from bread_transfer.targets import BreadTransferGeometry


MOTION_CONFIRMATION = "MOVE_BREAD"


def _atomic_json(path: Path, record: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    temporary.replace(path)


def _load_scene(path: Path) -> dict:
    source = Path(path).expanduser().resolve()
    value = json.loads(source.read_text(encoding="utf-8"))
    if (value.get("schema") != "bread_transfer_scene_capture_v1" or
            value.get("complete") is not True or
            set(value.get("objects", {})) != {
                "bread", "source_holder", "target_holder"}):
        raise ValueError("bread transfer needs one complete three-object capture")
    if value.get("planning_ready") is not True:
        raise ValueError(
            "bread transfer scene is diagnostic-only, not planning-ready: "
            + repr(value.get("planning_blockers", [])))
    return value


def _pose(scene: dict, role: str) -> np.ndarray:
    pose = np.asarray(scene["objects"][role]["pose_robot"], dtype=np.float64)
    if (pose.shape != (4, 4) or not np.all(np.isfinite(pose)) or
            not np.allclose(pose[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8)):
        raise ValueError(f"invalid robot pose for {role}")
    return pose


def _asset_paths(root: Path) -> tuple[Path, Path, Path]:
    root = Path(root).expanduser().resolve()
    task = root / "bread_transfer_task.json"
    bread = (
        root / "object_processing" / "bread_slice_rigid_v1" /
        "processed_data" / "mesh" / "coacd.obj")
    holder = (
        root / "object_processing" / "bread_slice_stand_v1" /
        "processed_data" / "mesh" / "static_collision.obj")
    for path in (task, bread, holder):
        if not path.is_file():
            raise FileNotFoundError(path)
    return task, bread, holder


def _save_trajectories(path: Path, plan) -> None:
    np.savez_compressed(
        path,
        pickup=np.asarray(plan.pickup.traj, dtype=np.float32),
        extraction=plan.extraction,
        transfer=plan.transfer,
        nominal_descent=plan.nominal_descent,
        nominal_retreat=plan.nominal_retreat,
        retract=plan.retract,
        wrist_pick=np.asarray(plan.pickup.wrist_se3, dtype=np.float64))


def _execute_plan(
    *, executor, planner, plan, observe_held_bread_pose=None,
) -> dict[str, Any]:
    """Execute nominal motion or correct from an online held-bread pose."""
    stages: list[dict[str, Any]] = []

    def run(name: str, function):
        started = time.time()
        try:
            value = function()
        except BaseException as exc:
            stages.append({
                "stage": name, "started_utc_s": started,
                "finished_utc_s": time.time(), "success": False,
                "error_type": type(exc).__name__, "error": str(exc),
            })
            raise
        stages.append({
            "stage": name, "started_utc_s": started,
            "finished_utc_s": time.time(), "success": True,
        })
        return value

    executor.set_speed_profile_planner(planner)
    measured_grasp_q = run(
        "pickup_close",
        lambda: executor.execute(
            plan.pickup, planner=planner, scene_cfg=plan.scene_pickup,
            skip_lift=True, start_from_current=True))
    if measured_grasp_q is None:
        raise RuntimeError("bread pickup did not return a measured Robotiq grasp")

    run("source_holder_axis_extraction", lambda: executor.execute_lift(
        plan.extraction, measured_grasp_q))
    run("transfer_to_target_preplacement", lambda: executor.execute_lift(
        plan.transfer, measured_grasp_q))

    correction = None
    descent = plan.nominal_descent
    if observe_held_bread_pose is not None:
        observed_bread = run(
            "observe_held_bread_at_preplacement",
            observe_held_bread_pose)
        current_arm = np.asarray(executor.get_arm_qpos(), dtype=np.float32)[:7]
        current_hand, _held_state_source = executor.get_hand_qpos()
        current = np.concatenate([
            current_arm, np.asarray(current_hand, dtype=np.float32)])
        correction = run(
            "plan_full_se3_preplacement_correction",
            lambda: plan_preplacement_correction(
                planner=planner, current_full_qpos=current,
                T_robot_bread_observed=observed_bread,
                T_robot_bread_target=plan.targets.T_robot_bread_preplacement,
                scene_cfg=plan.scene_pickup))
        run("execute_full_se3_preplacement_correction",
            lambda: executor.execute_lift(
                correction.trajectory, measured_grasp_q))
        descent = run(
            "plan_corrected_target_holder_axis_descent",
            lambda: plan_target_axis_descent(
                planner=planner,
                start_full_qpos=correction.trajectory[-1],
                targets=plan.targets, scene_cfg=plan.scene_pickup))
    run("target_holder_axis_descent", lambda: executor.execute_lift(
        descent, measured_grasp_q))
    run("release", lambda: executor.release(
        plan.pickup, open_to_init=True))

    open_q, open_source = executor.get_hand_qpos()
    open_q = np.asarray(open_q, dtype=np.float64)
    retreat = plan.nominal_retreat
    if correction is not None:
        released = np.asarray(descent[-1], dtype=np.float32).copy()
        released[7:] = open_q
        retreat = run(
            "plan_corrected_target_holder_axis_retreat",
            lambda: plan_target_axis_retreat(
                planner=planner, released_full_qpos=released,
                targets=plan.targets, scene_cfg=plan.scene_released))
    run("target_holder_axis_retreat", lambda: executor.follow_joint_trajectory(
        retreat, np.tile(open_q, (len(retreat), 1))))
    executor.set_speed_profile_object(plan.scene_released)
    run("clear_view_retract", lambda: executor.follow_joint_trajectory(
        plan.retract, np.tile(open_q, (len(plan.retract), 1))))
    return {
        "measured_grasp_q": np.asarray(measured_grasp_q).tolist(),
        "open_hand_q": open_q.tolist(),
        "open_hand_source": open_source,
        "preplacement_correction": (
            None if correction is None else correction.to_record()),
        "stages": stages,
    }


def run_bread_transfer(
    *, scene_poses: Path, asset_root: Path, output_dir: Path,
    start_q: np.ndarray | None, execute: bool, read_live_start: bool,
    motion_confirmation: str, robot_config: Path | None,
    online_preplacement_correction: bool = False,
    remote_runtime_root: Path = Path(
        "/home/capture4/hyunsu/bread_transfer_runtime_20261217"),
    init_ports: tuple[int, int, int] = (15106, 15107, 16993),
) -> dict:
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    scene = _load_scene(scene_poses)
    task_path, bread_mesh, holder_mesh = _asset_paths(asset_root)
    geometry = BreadTransferGeometry.load(task_path)
    planner = new_bread_planner(use_cuda_graph=False)
    executor = None
    restore_runtime = None
    try:
        if execute and motion_confirmation != MOTION_CONFIRMATION:
            raise PermissionError(
                f"--execute requires --motion-confirmation {MOTION_CONFIRMATION}")
        if execute or read_live_start:
            if robot_config is None:
                raise ValueError(
                    "--execute/--read-live-start requires --robot-config")
            from plan_socket_relocation import _executor
            executor, restore_runtime = _executor(robot_config)
            executor.set_speed_profile_planner(planner)
            arm_q = np.asarray(executor.get_arm_qpos(), dtype=np.float64)[:7]
            hand_q, state_source = executor.get_hand_qpos()
            planned_start = np.concatenate([
                arm_q, np.asarray(hand_q, dtype=np.float64)])
        else:
            if start_q is None:
                raise ValueError(
                    "plan-only mode requires --read-live-start or eight "
                    "--start-q values")
            planned_start = np.asarray(start_q, dtype=np.float64)
            state_source = "command_line"

        plan = plan_bread_transfer(
            planner=planner,
            start_full_qpos=planned_start,
            geometry=geometry,
            base_cuboids=scene["base_scene"]["cuboid"],
            bread_mesh=bread_mesh,
            holder_mesh=holder_mesh,
            T_robot_bread=_pose(scene, "bread"),
            T_robot_source_holder=_pose(scene, "source_holder"),
            T_robot_target_holder=_pose(scene, "target_holder"))
        plan_path = output / "planned_trajectories.npz"
        _save_trajectories(plan_path, plan)
        report = {
            "schema": "bread_holder_transfer_run_v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "preflight_passed",
            "scene_poses": str(Path(scene_poses).expanduser().resolve()),
            "asset_root": str(Path(asset_root).expanduser().resolve()),
            "start_q_source": state_source,
            "start_q": planned_start.tolist(),
            "plan": plan.to_record(),
            "planned_trajectories": str(plan_path),
            "execution": None,
            "online_preplacement_correction":
                bool(online_preplacement_correction),
        }
        _atomic_json(output / "run.json", report)
        if execute:
            report["status"] = "execution_started"
            _atomic_json(output / "run.json", report)
            try:
                observe_held_bread_pose = None
                if online_preplacement_correction:
                    def observe_held_bread_pose():
                        from capture_bread_scene import capture_bread_scene

                        observed_dir = output / "held_bread_preplacement"
                        observed = capture_bread_scene(
                            launch_config=Path(scene["launch_config"]),
                            runtime_config=Path(scene["runtime_config"]),
                            asset_root=Path(asset_root),
                            foundpose_root=Path(
                                scene["objects"]["bread"]["foundpose_root"]
                            ).parent,
                            remote_runtime_root=Path(remote_runtime_root),
                            output_dir=observed_dir,
                            init_ports=tuple(init_ports),
                            measured_roles=("bread",))
                        return np.asarray(
                            observed["objects"]["bread"]["pose_robot"],
                            dtype=np.float64)

                report["execution"] = _execute_plan(
                    executor=executor, planner=planner, plan=plan,
                    observe_held_bread_pose=observe_held_bread_pose)
                report["status"] = "executed"
            except BaseException as exc:
                report["status"] = "execution_failed"
                report["execution_failure"] = {
                    "error_type": type(exc).__name__, "error": str(exc)}
                _atomic_json(output / "run.json", report)
                raise
            _atomic_json(output / "run.json", report)
        return report
    finally:
        if executor is not None:
            executor.shutdown()
        if restore_runtime is not None:
            restore_runtime()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-poses", type=Path, required=True)
    parser.add_argument(
        "--asset-root", type=Path,
        default=Path(
            "/home/hyunsu/precision_insertion_project/assets/"
            "bread_transfer_20261217_final"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-q", nargs=8, type=float)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--read-live-start", action="store_true",
        help="Read the current FR3/Robotiq state for plan-only preflight.")
    parser.add_argument("--motion-confirmation", default="")
    parser.add_argument(
        "--robot-config", type=Path,
        default=(Path(os.environ["PRECISION_ROBOT_CONFIG"])
                 if os.environ.get("PRECISION_ROBOT_CONFIG") else None))
    parser.add_argument(
        "--online-preplacement-correction", action="store_true",
        help=(
            "Reobserve held bread with four views at preplacement, correct "
            "full SE(3), then plan the holder-axis descent."))
    parser.add_argument(
        "--remote-runtime-root", type=Path,
        default=Path(
            "/home/capture4/hyunsu/bread_transfer_runtime_20261217"))
    parser.add_argument(
        "--init-ports", nargs=3, type=int, default=(15106, 15107, 16993),
        metavar=("MASK", "POSE", "CMD"))
    args = parser.parse_args(argv)
    result = run_bread_transfer(
        scene_poses=args.scene_poses,
        asset_root=args.asset_root,
        output_dir=args.output_dir,
        start_q=(None if args.start_q is None else
                 np.asarray(args.start_q, dtype=np.float64)),
        execute=args.execute,
        read_live_start=args.read_live_start,
        motion_confirmation=args.motion_confirmation,
        robot_config=args.robot_config,
        online_preplacement_correction=args.online_preplacement_correction,
        remote_runtime_root=args.remote_runtime_root,
        init_ports=tuple(args.init_ports))
    print(json.dumps({
        "status": result["status"],
        "run": str(Path(args.output_dir).expanduser().resolve() / "run.json"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
