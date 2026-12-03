#!/usr/bin/env python3
"""Measure current ChArUco board as the campaign placement workspace.

This is saved-image geometry only: it does not connect to or command a robot.
Input PNGs are original capture4 pixels and use the selected launch's
commissioned intrinsics, extrinsics and hand-eye transform.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from precision_insertion.campaign_workspace import (
    workspace_from_charuco_measurement,
)
from precision_insertion.session_launch import (
    load_session_launch, register_profile_charuco_board,
)
from src.execution.charuco_tabletop import (
    measure_tabletop_from_images, save_tabletop_measurement,
)


CAMERA_ORDER = ("26053248", "25322639", "25305462", "25322642")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _project(points_robot: np.ndarray, serial: str, launch) -> np.ndarray:
    points = np.asarray(points_robot, dtype=np.float64)
    world = (launch.c2r[:3, :3] @ points.T).T + launch.c2r[:3, 3]
    extrinsic = np.asarray(launch.extrinsics_full[serial], dtype=np.float64)
    rotation, _ = cv2.Rodrigues(extrinsic[:3, :3])
    intrinsic = launch.intrinsics_full[serial]
    pixels, _ = cv2.projectPoints(
        world, rotation, extrinsic[:3, 3],
        np.asarray(intrinsic["K_orig"], dtype=np.float64),
        np.asarray(intrinsic["dist_params"], dtype=np.float64))
    return pixels.reshape(-1, 2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--launch-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minimum-board-corners", type=int, default=36)
    parser.add_argument("--max-reprojection-px", type=float, default=4.0)
    parser.add_argument("--max-fit-error-mm", type=float, default=6.0)
    args = parser.parse_args()
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    launch = load_session_launch(
        args.launch_config.expanduser().resolve(),
        evidence_dir_override=output / "_unused_session_evidence",
        allow_existing_evidence=True)
    launch = replace(
        launch, board_id="9",
        minimum_board_corners=args.minimum_board_corners,
        board_fit_camera_ids=tuple(CAMERA_ORDER))
    register_profile_charuco_board(launch)
    source = args.source.expanduser().resolve()
    images, hashes = {}, {}
    for serial in CAMERA_ORDER:
        path = source / f"{serial}.png"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != launch.image_hw:
            raise ValueError(f"missing or wrong-sized current frame: {path}")
        images[serial] = image
        hashes[serial] = _sha(path)
    measurement = measure_tabletop_from_images(
        images, launch.intrinsics_full, launch.extrinsics_full, launch.c2r,
        board_id="9", minimum_board_corners=args.minimum_board_corners,
        max_reprojection_px=args.max_reprojection_px,
        max_fit_error_m=args.max_fit_error_mm / 1000.0)
    save_tabletop_measurement(measurement, output)
    workspace = workspace_from_charuco_measurement(
        measurement, source_images={
            serial: str(source / f"{serial}.png") for serial in CAMERA_ORDER})
    workspace["source_image_sha256"] = hashes
    workspace_path = output / "board_workspace.json"
    workspace_path.write_text(
        json.dumps(workspace, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")

    outer = np.asarray(workspace["vertices_robot_m"], dtype=np.float64)
    panels = []
    for serial in CAMERA_ORDER:
        overlay = images[serial].copy()
        pixels = np.rint(_project(outer, serial, launch)).astype(np.int32)
        cv2.polylines(overlay, [pixels], True, (0, 255, 255), 8,
                      cv2.LINE_AA)
        path = output / f"{serial}_board_boundary.png"
        cv2.imwrite(str(path), overlay, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        panels.append(cv2.resize(overlay, (1024, 768),
                                 interpolation=cv2.INTER_AREA))
    composite = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))
    cv2.imwrite(str(output / "board_boundary_4view.png"), composite,
                [cv2.IMWRITE_PNG_COMPRESSION, 1])
    print(json.dumps({
        "workspace": str(workspace_path),
        "overlay": str(output / "board_boundary_4view.png"),
        "board_size_m": workspace["board_size_m"],
        "vertices_xy_robot_m": workspace["vertices_xy_robot_m"],
        "metrics": measurement["metrics"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
