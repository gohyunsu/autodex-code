#!/usr/bin/env python3
"""Plan or execute one full-SE(3) bread transfer between measured holders.

Planning is the default. Robot motion requires both --execute and the explicit
MOVE_BREAD confirmation token. All trajectories are preflighted before the
first command. The source extraction follows the local CAD axis of the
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

from bread_transfer.planning import new_bread_planner, plan_bread_transfer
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


def _execute_plan(*, executor, planner, plan) -> dict[str, Any]:
    """Execute the already-preflighted chain without inventing new geometry."""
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
    run("target_holder_axis_descent", lambda: executor.execute_lift(
        plan.nominal_descent, measured_grasp_q))
    run("release", lambda: executor.release(
        plan.pickup, open_to_init=True))

    open_q, open_source = executor.get_hand_qpos()
    open_q = np.asarray(open_q, dtype=np.float64)
    run("target_holder_axis_retreat", lambda: executor.follow_joint_trajectory(
        plan.nominal_retreat,
        np.tile(open_q, (len(plan.nominal_retreat), 1))))
    executor.set_speed_profile_object(plan.scene_released)
    run("clear_view_retract", lambda: executor.follow_joint_trajectory(
        plan.retract, np.tile(open_q, (len(plan.retract), 1))))
    return {
        "measured_grasp_q": np.asarray(measured_grasp_q).tolist(),
        "open_hand_q": open_q.tolist(),
        "open_hand_source": open_source,
        "stages": stages,
    }


def run_bread_transfer(
    *, scene_poses: Path, asset_root: Path, output_dir: Path,
    start_q: np.ndarray | None, execute: bool, read_live_start: bool,
    motion_confirmation: str, robot_config: Path | None,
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
        }
        _atomic_json(output / "run.json", report)
        if execute:
            report["status"] = "execution_started"
            _atomic_json(output / "run.json", report)
            try:
                report["execution"] = _execute_plan(
                    executor=executor, planner=planner, plan=plan)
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
        robot_config=args.robot_config)
    print(json.dumps({
        "status": result["status"],
        "run": str(Path(args.output_dir).expanduser().resolve() / "run.json"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
