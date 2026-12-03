"""Measured board workspace for repeated precision-insertion placement.

The live perception pipeline remains board-free. This module gives campaign
re-placement a separate measured domain: the complete physical ChArUco board
in robot coordinates. No extra edge margin is introduced.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np

from .geometry import validate_se3


SCHEMA = "precision_insertion_charuco_campaign_workspace_v1"


def _as_ccw(vertices_xy: np.ndarray) -> np.ndarray:
    vertices = np.asarray(vertices_xy, dtype=np.float64).reshape(4, 2)
    if not np.isfinite(vertices).all():
        raise ValueError("workspace vertices must be finite")
    center = vertices.mean(axis=0)
    order = np.argsort(np.arctan2(
        vertices[:, 1] - center[1], vertices[:, 0] - center[0]))
    vertices = vertices[order]
    edges = np.roll(vertices, -1, axis=0) - vertices
    following = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    if np.min(cross) <= 1e-10:
        raise ValueError("workspace must be a convex quadrilateral")
    return vertices


def workspace_from_charuco_measurement(
        measurement: Mapping, *, source_images: Mapping[str, str] | None = None,
) -> dict:
    """Recover the complete checkerboard boundary from a fitted board pose."""
    from src.execution.charuco_tabletop import _board_corner_model

    board_id = str(measurement.get("board", ""))
    if board_id not in {"9", "11"}:
        raise ValueError("campaign workspace needs measured board 9 or 11")
    transform = validate_se3(np.asarray(measurement["T_robot_board"]),
                             name="T_robot_board")
    model = np.asarray(_board_corner_model(board_id), dtype=np.float64)
    ux = np.unique(model[:, 0])
    vy = np.unique(model[:, 1])
    if len(ux) < 2 or len(vy) < 2:
        raise ValueError("Charuco model lacks a two-dimensional lattice")
    du = float(np.median(np.diff(ux)))
    dv = float(np.median(np.diff(vy)))
    if (not np.allclose(np.diff(ux), du) or
            not np.allclose(np.diff(vy), dv)):
        raise ValueError("Charuco lattice spacing is not uniform")
    outer_local = np.asarray([
        [ux.min() - du, vy.min() - dv, 0.0],
        [ux.max() + du, vy.min() - dv, 0.0],
        [ux.max() + du, vy.max() + dv, 0.0],
        [ux.min() - du, vy.max() + dv, 0.0],
    ], dtype=np.float64)
    outer_robot = (
        transform[:3, :3] @ outer_local.T).T + transform[:3, 3]
    vertices_xy = _as_ccw(outer_robot[:, :2])
    return {
        "schema": SCHEMA,
        "frame": "robot_base",
        "board_id": board_id,
        "T_robot_board": transform.tolist(),
        "vertices_robot_m": outer_robot.tolist(),
        "vertices_xy_robot_m": vertices_xy.tolist(),
        "board_size_m": [float(ux.max() - ux.min() + 2.0 * du),
                         float(vy.max() - vy.min() + 2.0 * dv)],
        "table_surface_z_m": float(measurement["table_surface_z_m"]),
        "measurement_quality": measurement.get("metrics", {}),
        "source_images": dict(source_images or {}),
        "boundary_policy": (
            "complete transformed key mesh inside measured physical board; "
            "no additional edge margin"),
    }


def load_campaign_workspace(path: str | Path) -> dict:
    source = Path(path).expanduser().resolve()
    record = json.loads(source.read_text(encoding="utf-8"))
    if record.get("schema") != SCHEMA or record.get("frame") != "robot_base":
        raise ValueError("invalid campaign workspace")
    vertices = _as_ccw(record["vertices_xy_robot_m"])
    record["vertices_xy_robot_m"] = vertices.tolist()
    record["path"] = str(source)
    return record


def mesh_workspace_clearance(
        *, mesh_vertices_local_m: np.ndarray,
        target_pose_robot: np.ndarray, workspace: Mapping,
) -> dict:
    """Return signed board-edge clearance for a transformed key mesh."""
    pose = validate_se3(target_pose_robot, name="campaign target pose")
    local = np.asarray(mesh_vertices_local_m, dtype=np.float64).reshape(-1, 3)
    if len(local) < 4 or not np.isfinite(local).all():
        raise ValueError("campaign key mesh is invalid")
    vertices = _as_ccw(workspace["vertices_xy_robot_m"])
    robot = (pose[:3, :3] @ local.T).T + pose[:3, 3]
    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(edges, axis=1)
    rel = robot[:, None, :2] - vertices[None, :, :]
    signed = (edges[None, :, 0] * rel[:, :, 1] -
              edges[None, :, 1] * rel[:, :, 0]) / lengths[None, :]
    per_vertex = signed.min(axis=1)
    clearance = float(per_vertex.min())
    return {
        "inside": bool(clearance >= -1e-6),
        "minimum_board_edge_clearance_m": clearance,
        "outside_mesh_vertices": int(np.count_nonzero(per_vertex < -1e-6)),
        "mesh_vertices_checked": int(len(local)),
        "workspace_path": workspace.get("path"),
        "boundary_policy": workspace.get("boundary_policy"),
    }
