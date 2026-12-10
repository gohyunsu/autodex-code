"""Load a one-time measured support plane for board-free runtime sessions."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


TABLE_PLANE_SCHEMA = "precision_insertion_table_plane_v1"


def support_frame_from_plane(point_robot_m, normal_robot) -> np.ndarray:
    """Build a deterministic +Z-up support frame from a measured plane."""
    point = np.asarray(point_robot_m, dtype=float)
    normal = np.asarray(normal_robot, dtype=float)
    if (point.shape != (3,) or normal.shape != (3,) or
            not np.all(np.isfinite(point)) or
            not np.all(np.isfinite(normal)) or np.linalg.norm(normal) < 1e-9):
        raise ValueError("support plane needs a finite point and normal")
    normal = normal / np.linalg.norm(normal)
    if normal[2] < 0:
        normal = -normal
    reference = np.array([1.0, 0.0, 0.0])
    x_axis = reference - np.dot(reference, normal) * normal
    if np.linalg.norm(x_axis) < 1e-6:
        reference = np.array([0.0, 1.0, 0.0])
        x_axis = reference - np.dot(reference, normal) * normal
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(normal, x_axis)
    frame = np.eye(4)
    frame[:3, :3] = np.column_stack((x_axis, y_axis, normal))
    frame[:3, 3] = point
    return frame


def load_table_surface(path: str | Path) -> dict:
    """Return the measured robot-frame support plane and an upright frame.

    Older records that contain only ``table_surface_z_m`` remain usable as a
    horizontal plane.  New capture4 records retain the fitted point and normal
    so board-free socket localization uses the measured surface tilt rather
    than silently replacing it with world Z.
    """
    source = Path(path).expanduser().resolve()
    record = json.loads(source.read_text(encoding="utf-8"))
    value = record.get("table_surface_z_m") if isinstance(record, dict) else None
    if (record.get("schema") != TABLE_PLANE_SCHEMA or
            type(value) not in (int, float) or not math.isfinite(value)):
        raise ValueError(f"invalid measured table-plane record: {source}")
    point = np.asarray(record.get(
        "plane_point_robot_m", [0.0, 0.0, float(value)]), dtype=float)
    normal = np.asarray(record.get(
        "normal_robot", [0.0, 0.0, 1.0]), dtype=float)
    try:
        frame = support_frame_from_plane(point, normal)
    except ValueError as exc:
        raise ValueError(
            f"invalid measured table-plane geometry: {source}") from exc
    normal = frame[:3, 2]
    return {
        "table_surface_z_m": float(value),
        "plane_point_robot_m": point,
        "normal_robot": normal,
        "T_robot_support": frame,
    }


def load_table_surface_z(path: str | Path) -> float:
    """Return the robot-frame support height from a table-plane record."""
    return load_table_surface(path)["table_surface_z_m"]


def session_support_plane_robot(calibration) -> tuple[np.ndarray, float]:
    """Return the frozen session support plane in the robot frame.

    ChArUco sessions describe the plane with ``T_robot_board``.  Board-free
    sessions store the commissioned plane point and normal directly.  Legacy
    board-free records that predate those fields remain a horizontal-plane
    fallback, but current records preserve their measured tilt.
    """
    support = getattr(calibration, "board", None)
    if not isinstance(support, dict):
        raise ValueError("session support surface is missing")
    if "T_robot_board" in support:
        from .geometry import validate_se3

        pose = validate_se3(support["T_robot_board"],
                            name="measured board pose")
        normal = -pose[:3, 2]
        return normal, float(np.dot(pose[:3, 3], normal))
    height = support.get("table_surface_z_m")
    if (support.get("source") != "configured_table_surface" or
            type(height) not in (int, float) or
            not math.isfinite(float(height))):
        raise ValueError("board-free session has no calibrated table plane")
    point = support.get("plane_point_robot_m", [0.0, 0.0, float(height)])
    normal = support.get("normal_robot", [0.0, 0.0, 1.0])
    frame = support_frame_from_plane(point, normal)
    up = frame[:3, 2]
    return up, float(np.dot(frame[:3, 3], up))


def mesh_translation_z_on_support_plane(
        *, rotated_vertices_robot, translation_xy_robot, calibration,
) -> float:
    """Return the Z translation that puts a rotated mesh on the support plane.

    ``rotated_vertices_robot`` contains mesh vertices after rotation but before
    translation.  X/Y translation is already fixed by the requested object
    centre.  Solving the plane equation for translation Z makes the minimum
    signed mesh distance exactly zero, including for a tilted board-free plane.
    """
    vertices = np.asarray(rotated_vertices_robot, dtype=float)
    xy = np.asarray(translation_xy_robot, dtype=float)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or
            not np.all(np.isfinite(vertices))):
        raise ValueError("rotated mesh vertices must be a finite Nx3 array")
    if xy.shape != (2,) or not np.all(np.isfinite(xy)):
        raise ValueError("mesh translation XY must contain two finite values")
    normal, offset = session_support_plane_robot(calibration)
    if abs(float(normal[2])) < 1e-9:
        raise ValueError("support plane cannot solve mesh translation Z")
    minimum_rotated_projection = float(np.min(vertices @ normal))
    return float((offset - minimum_rotated_projection -
                  float(normal[:2] @ xy)) / normal[2])


def snap_mesh_pose_to_support_plane(
        *, mesh_vertices_local, T_robot_object, calibration,
) -> tuple[np.ndarray, float]:
    """Snap an observed tabletop pose onto the measured support plane.

    Multi-view pose estimation can recover the object's orientation and XY
    while leaving a small translation error along the support normal. For an
    observation captured after the open gripper has cleared the tabletop, the
    physical support contact is known. Preserve the measured rotation and XY
    and solve only the robot-frame Z translation that makes the CAD support
    point touch the calibrated plane.

    The returned scalar is the raw minimum signed mesh-to-plane distance in
    metres. It is retained as evidence; it is not an admission threshold.
    """
    vertices = np.asarray(mesh_vertices_local, dtype=float)
    pose = np.asarray(T_robot_object, dtype=float)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or
            not np.all(np.isfinite(vertices))):
        raise ValueError("mesh vertices must be a finite Nx3 array")
    if (pose.shape != (4, 4) or not np.all(np.isfinite(pose)) or
            not np.allclose(pose[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8)):
        raise ValueError("object pose must be a finite homogeneous transform")
    rotated = vertices @ pose[:3, :3].T
    normal, offset = session_support_plane_robot(calibration)
    raw_minimum_distance = float(np.min(
        (rotated + pose[:3, 3]) @ normal) - offset)
    snapped = pose.copy()
    snapped[2, 3] = mesh_translation_z_on_support_plane(
        rotated_vertices_robot=rotated,
        translation_xy_robot=snapped[:2, 3], calibration=calibration)
    return snapped, raw_minimum_distance
