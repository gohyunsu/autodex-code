#!/usr/bin/env python3
"""Convert one saved seated-key extraction plan into a Blender trajectory.

The output replays the exact saved arm/Robotiq joint paths.  The key is fixed
in the socket before closure, rigidly attached through withdrawal/transfer,
and held at the commanded release pose afterward; free-fall is intentionally
not simulated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from yourdfpy import URDF

from precision_insertion.assets import AssetPaths, selected_robot_urdf
from precision_insertion.config import select_mode


def _indices(length: int, stride: int) -> np.ndarray:
    values = np.arange(0, length, stride, dtype=int)
    if values[-1] != length - 1:
        values = np.r_[values, length - 1]
    return values


def prepare(report_path: Path, output: Path, *, stride: int) -> None:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    archive = Path(report["paths"]["path"]).resolve()
    task_geometry = Path(report["sources"]["task_geometry"]["path"]).resolve()
    shared_root = task_geometry.parents[4]
    mode = select_mode("cylinder", 5)
    assets = AssetPaths(shared_root, mode)
    geometry = json.loads(task_geometry.read_text(encoding="utf-8"))
    seated_key = np.asarray(report["seated_key_pose_robot"], dtype=float)
    drop_key = np.asarray(report["drop_key_pose_robot"], dtype=float)
    key_hand = np.asarray(report["T_key_hand"], dtype=float)
    socket_key = np.asarray(geometry["T_socket_key_seated"], dtype=float)
    socket_pose = seated_key @ np.linalg.inv(socket_key)

    robot_path = selected_robot_urdf().resolve()
    robot = URDF.load(str(robot_path), build_scene_graph=True,
                      load_meshes=False)
    joint_names = [joint.name for joint in robot.actuated_joints]
    if joint_names[-1] != "robotiq_85_left_knuckle_joint":
        raise ValueError("selected robot is not the commissioned Robotiq URDF")

    key_mesh_path = assets.raw_mesh(mode.key_object).resolve()
    key_mesh = trimesh.load(key_mesh_path, force="mesh", process=False)
    original_key = np.asarray(report["original_key_pose_robot"], dtype=float)
    original_vertices = trimesh.transform_points(
        key_mesh.vertices, original_key)
    table_z = float(original_vertices[:, 2].min())

    q_parts: list[np.ndarray] = []
    key_parts: list[np.ndarray] = []
    phase_parts: list[np.ndarray] = []

    def append_fixed(name: str, path: np.ndarray, key_pose: np.ndarray) -> None:
        choose = _indices(len(path), stride)
        q_parts.append(path[choose])
        key_parts.append(np.repeat(key_pose[None], len(choose), axis=0))
        phase_parts.append(np.repeat(name, len(choose)))

    def hand_pose(q: np.ndarray) -> np.ndarray:
        robot.update_cfg(dict(zip(joint_names, q)))
        return np.asarray(robot.get_transform(
            "robotiq_85_base_link", "base"), dtype=float)

    with np.load(archive, allow_pickle=False) as data:
        pickup = np.asarray(data["pickup_approach"], dtype=float)
        withdrawal = np.asarray(data["axis_withdrawal"], dtype=float)
        transfer = np.asarray(data["held_transfer"], dtype=float)
        lift = np.asarray(data["post_release_lift"], dtype=float)
        retract = np.asarray(data["open_retract"], dtype=float)

    append_fixed("approach", pickup, seated_key)
    closing = np.repeat(pickup[-1:,:], 10, axis=0)
    closing[:, 7] = np.linspace(pickup[-1, 7],
                                float(report["nominal_grasp_q"][0]), 10)
    append_fixed("close", closing, seated_key)

    for name, path in (("withdraw", withdrawal), ("transfer", transfer)):
        choose = _indices(len(path), stride)
        selected = path[choose].copy()
        selected[:, 7] = float(report["nominal_grasp_q"][0])
        q_parts.append(selected)
        key_parts.append(np.asarray([
            hand_pose(row) @ np.linalg.inv(key_hand) for row in selected
        ]))
        phase_parts.append(np.repeat(name, len(selected)))

    opening = np.repeat(transfer[-1:,:], 10, axis=0)
    opening[:, 7] = np.linspace(float(report["nominal_grasp_q"][0]), 0.0, 10)
    append_fixed("release", opening, drop_key)
    append_fixed("post_release_lift", lift, drop_key)
    append_fixed("clear_view", retract, drop_key)

    qpos = np.concatenate(q_parts)
    object_pose = np.concatenate(key_parts)
    phase = np.concatenate(phase_parts)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        qpos=qpos.astype(np.float32),
        phase=phase,
        object_pose=object_pose.astype(np.float32),
        socket_pose=socket_pose.astype(np.float32),
        joint_names=np.asarray(joint_names),
        object_mesh_path=np.asarray(str(key_mesh_path)),
        socket_mesh_path=np.asarray(str(assets.raw_mesh(mode.socket_object).resolve())),
        robot_urdf_path=np.asarray(str(robot_path)),
        table_surface_z_m=np.asarray(table_z),
        source_report=np.asarray(str(report_path)),
        replay_scope=np.asarray(
            "exact_planned_robot_paths_free_fall_not_simulated"),
    )
    print(json.dumps({"output": str(output), "frames": len(qpos),
                      "phases": {name: int(np.count_nonzero(phase == name))
                                 for name in np.unique(phase)}}, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=8)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("stride must be positive")
    prepare(args.report.expanduser().resolve(),
            args.output.expanduser().resolve(), stride=args.stride)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
