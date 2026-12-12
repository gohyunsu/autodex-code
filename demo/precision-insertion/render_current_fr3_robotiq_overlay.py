#!/usr/bin/env python3
"""Render a read-only current-FK FR3/Robotiq four-view overlay."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
from yourdfpy import URDF
from probe_robot_feedback_only import read_arm_feedback
from precision_insertion.assets import selected_robot_urdf
from precision_insertion.camera_stream import open_autodex_camera_stream
from precision_insertion.end_effector import robotiq_q_from_position
from precision_insertion.live_capture import collect_board_snapshot
from precision_insertion.robotiq_remote import RobotiqRemote
from precision_insertion.session_launch import load_session_launch, open_session_cameras
from src.visualization.overlay_robot_video import RobotOverlayRenderer

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--launch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    launch = load_session_launch(args.launch.expanduser().resolve(), allow_existing_evidence=True)
    arm = read_arm_feedback(host="127.0.0.1", port=5556, timeout_s=5.0)
    gripper = RobotiqRemote(timeout_ms=3000)
    try:
        hand = gripper.read_state()
    finally:
        gripper.end()
    q = np.r_[np.asarray(arm["last"]["qpos"], dtype=np.float64),
              robotiq_q_from_position(hand["position"])]
    with open_autodex_camera_stream(
            launch.pc_list, capture_ips=launch.capture_ips,
            name=f"precision_current_overlay_{time.time_ns()}",
            acquisition_mode=launch.camera_acquisition_mode):
        with open_session_cameras(launch) as cameras:
            snapshot = collect_board_snapshot(
                snapshot_orchestrator=cameras.snapshot_orchestrator,
                calibrated_camera_ids=launch.camera_ids,
                acquisition_metadata_for_request=(
                    cameras.acquisition_metadata_for_request),
                timeout_s=launch.board_timeout_s, verify_pixels=False)
    robot_path = selected_robot_urdf().resolve()
    robot = URDF.load(str(robot_path), build_scene_graph=True, load_meshes=True)
    joints = [joint.name for joint in robot.actuated_joints]
    if len(joints) != len(q):
        raise RuntimeError(f"URDF has {len(joints)} joints; feedback has {len(q)}")
    robot.update_cfg(dict(zip(joints, q)))
    names, meshes, poses = [], [], []
    for name in sorted(robot.scene.geometry):
        pose, _ = robot.scene.graph.get(name)
        names.append(name)
        meshes.append(robot.scene.geometry[name])
        poses.append(np.asarray(pose, dtype=np.float64))
    frames, intrinsics, extrinsics = {}, {}, {}
    for serial in sorted(snapshot.images_bgr):
        record = launch.intrinsics_full[serial]
        K0 = np.asarray(record["K_orig"], dtype=np.float64)
        K1 = np.asarray(record["K_undist"], dtype=np.float64)
        dist = np.asarray(record["dist_params"], dtype=np.float64)
        frames[serial] = cv2.undistort(snapshot.images_bgr[serial], K0, dist, None, K1)
        intrinsics[serial] = {"intrinsics_undistort": K1}
        extrinsics[serial] = (np.asarray(launch.extrinsics_full[serial], dtype=np.float64)
                              @ np.asarray(launch.c2r, dtype=np.float64))[:3, :]
    first = frames[sorted(frames)[0]]
    renderer = RobotOverlayRenderer(meshes, names, {name: None for name in names},
                                    intrinsics, extrinsics, first.shape[0], first.shape[1])
    import torch
    for index, name in enumerate(names, start=1):
        if any(token in name.lower() for token in ("robotiq", "finger", "knuckle")):
            renderer.color_lut[index] = torch.as_tensor(
                [20.0, 220.0, 255.0], dtype=renderer.color_lut.dtype,
                device=renderer.color_lut.device)
            renderer.alpha_lut[index] = 0.58
        else:
            renderer.alpha_lut[index] = 0.35
    rendered = renderer.render(poses, [frames[serial] for serial in renderer.serials])
    tiles = []
    for serial, image in zip(renderer.serials, rendered):
        cv2.imwrite(str(output / f"{serial}_overlay.png"), image)
        tile = cv2.resize(image, (960, 720), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, serial, (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    grid = np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))
    grid_path = output / "fr3_robotiq_overlay_grid.png"
    cv2.imwrite(str(grid_path), grid)
    (output / "metadata.json").write_text(json.dumps({
        "schema": "current_fr3_robotiq_fk_overlay_v1",
        "scope": "read_only_current_fk_projection_no_motion",
        "captured_at_s": time.time(), "request_id": snapshot.request_id,
        "robot_urdf": str(robot_path), "joint_names": joints,
        "q_measured": q.tolist(), "robotiq_position": int(hand["position"]),
        "camera_ids": renderer.serials, "launch_config": str(args.launch.resolve()),
        "output_grid": str(grid_path),
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(grid_path)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
