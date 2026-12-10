#!/usr/bin/env python3
"""Project an ordered precision-insertion campaign grid into camera frames."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


CAMERA_ORDER = ("26053248", "25322639", "25305462", "25322642")


def _plane_z(x: float, y: float, support: dict) -> float:
    normal = np.asarray(support["normal_robot"], dtype=np.float64)
    point = np.asarray(support["plane_point_robot_m"], dtype=np.float64)
    if normal.shape != (3,) or point.shape != (3,) or abs(normal[2]) < 1e-8:
        raise ValueError("support surface must define a nonvertical robot-frame plane")
    return float(point[2] - (
        normal[0] * (x - point[0]) + normal[1] * (y - point[1])
    ) / normal[2])


def grid_points(
        manifest: dict, support: dict,
) -> tuple[np.ndarray, list[str], list[tuple[int, int]]]:
    """Return each unique manifest target rather than assuming a 3x3 grid."""
    unique = {}
    for slot in manifest.get("slots", ()):
        position_id = str(slot["position_id"])
        xy = tuple(map(float, slot["target_center_xy_robot_m"]))
        cell = (int(slot["grid_row"]), int(slot["grid_column"]))
        previous = unique.get(position_id)
        if previous is not None and previous != (cell, xy):
            raise ValueError(f"position {position_id} has inconsistent targets")
        unique[position_id] = (cell, xy)
    if not unique:
        raise ValueError("campaign has no grid positions")
    ordered = sorted(unique.items(), key=lambda item: item[1][0])
    points, labels, cells = [], [], []
    for position_id, (cell, (x, y)) in ordered:
        points.append((x, y, _plane_z(x, y, support)))
        labels.append(position_id)
        cells.append(cell)
    return np.asarray(points, dtype=np.float64), labels, cells


def project_points(points_robot: np.ndarray, serial: str,
                   calibration: dict) -> np.ndarray:
    camera = calibration["camera_calibration"]
    intrinsic = camera["intrinsics_full"][serial]
    camera_from_world = np.asarray(
        camera["extrinsics_full"][serial], dtype=np.float64)
    world_from_robot = np.asarray(calibration["c2r"], dtype=np.float64)
    points_world = (
        world_from_robot[:3, :3] @ points_robot.T
    ).T + world_from_robot[:3, 3]
    rotation_vector, _ = cv2.Rodrigues(camera_from_world[:3, :3])
    pixels, _ = cv2.projectPoints(
        points_world, rotation_vector, camera_from_world[:3, 3],
        np.asarray(intrinsic["K_orig"], dtype=np.float64),
        np.asarray(intrinsic["dist_params"], dtype=np.float64))
    return pixels.reshape(-1, 2)


def draw_overlay(image: np.ndarray, pixels: np.ndarray, labels: list[str],
                 cells: list[tuple[int, int]], serial: str) -> np.ndarray:
    view = image.copy()
    height, width = view.shape[:2]
    # Connect only adjacent cells. These segments visualize the robot-frame
    # 100 mm grid after projection, including camera perspective.
    for a, first in enumerate(cells):
        for b in range(a + 1, len(cells)):
            second = cells[b]
            if abs(first[0] - second[0]) + abs(first[1] - second[1]) == 1:
                cv2.line(view, tuple(np.rint(pixels[a]).astype(int)),
                         tuple(np.rint(pixels[b]).astype(int)),
                         (40, 190, 255), 4, cv2.LINE_AA)
    rows = []
    for index, (uv, label) in enumerate(zip(pixels, labels)):
        x, y = np.rint(uv).astype(int)
        visible = 0 <= x < width and 0 <= y < height
        rows.append({"label": label, "pixel": [float(uv[0]), float(uv[1])],
                     "visible": bool(visible)})
        palette = ((60, 235, 100), (60, 200, 255), (255, 170, 50))
        color = palette[cells[index][0] % len(palette)]
        cv2.circle(view, (x, y), 17, (15, 15, 15), -1, cv2.LINE_AA)
        cv2.circle(view, (x, y), 13, color, -1, cv2.LINE_AA)
        text_origin = (x + 18, y - 12)
        cv2.putText(view, label, text_origin, cv2.FONT_HERSHEY_SIMPLEX,
                    .72, (10, 10, 10), 5, cv2.LINE_AA)
        cv2.putText(view, label, text_origin, cv2.FONT_HERSHEY_SIMPLEX,
                    .72, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(view, serial, (28, 46), cv2.FONT_HERSHEY_SIMPLEX,
                .92, (10, 10, 10), 5, cv2.LINE_AA)
    cv2.putText(view, serial, (28, 46), cv2.FONT_HERSHEY_SIMPLEX,
                .92, (245, 245, 245), 2, cv2.LINE_AA)
    return view, rows


def render(source: Path, calibration_path: Path, manifest_path: Path,
           output: Path) -> dict:
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    points, labels, cells = grid_points(
        manifest, calibration["support_surface"])
    output.mkdir(parents=True, exist_ok=True)
    panels, views = [], {}
    for serial in CAMERA_ORDER:
        image = cv2.imread(str(source / f"{serial}.png"), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(source / f"{serial}.png")
        pixels = project_points(points, serial, calibration)
        overlay, rows = draw_overlay(image, pixels, labels, cells, serial)
        path = output / f"{serial}_grid_overlay.png"
        if not cv2.imwrite(str(path), overlay):
            raise RuntimeError(f"could not write {path}")
        panels.append(cv2.resize(overlay, (1024, 768),
                                 interpolation=cv2.INTER_AREA))
        views[serial] = {"output": str(path), "points": rows}
    composite = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))
    composite_path = output / "capture4_current_grid_overlay.png"
    if not cv2.imwrite(str(composite_path), composite):
        raise RuntimeError(f"could not write {composite_path}")
    report = {
        "schema": "precision_insertion_campaign_grid_overlay_v1",
        "scope": "read_only_projection_on_current_capture4_frames",
        "grid_points_robot_m": {
            label: point.tolist() for label, point in zip(labels, points)},
        "calibration": str(calibration_path.resolve()),
        "manifest": str(manifest_path.resolve()),
        "composite": str(composite_path), "views": views,
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(
        args.source.expanduser().resolve(),
        args.calibration.expanduser().resolve(),
        args.manifest.expanduser().resolve(),
        args.output.expanduser().resolve()), indent=2))


if __name__ == "__main__":
    main()
