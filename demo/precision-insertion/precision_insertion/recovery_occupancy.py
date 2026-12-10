"""Geometry-only routing for post-release key recovery.

This module does not decide insertion success. It only chooses whether the
existing seated-key extractor or the ordinary tabletop repose path should be
used after a no-label trial.
"""

from __future__ import annotations

import numpy as np

from .geometry import validate_se3


def classify_key_bore_occupancy(
        *, key_pose_robot, socket_pose_robot, task_geometry: dict) -> dict:
    """Return whether the key centreline intersects the finite socket bore.

    The test is invariant to the cylindrical key's D-infinity end exchange:
    it treats the two CAD endpoints as an unordered line segment. The bore
    radius is used directly because this is a recovery-route selector, not a
    claim that the full-radius key is collision-free or successfully seated.
    """
    key = validate_se3(key_pose_robot, name="recovery T_robot_key")
    socket = validate_se3(socket_pose_robot, name="recovery T_robot_socket")
    frame = task_geometry["key_frame"]
    rear_z = float(frame["grasp_rear_z_m"])
    tip_z = float(frame["tip_z_m"])
    bottom_z = float(task_geometry["socket_bore_bottom_z_m"])
    rim_z = float(task_geometry["socket_rim_z_m"])
    radius = float(task_geometry["socket_bore_radius_m"])
    if not (tip_z > rear_z and rim_z > bottom_z and radius > 0):
        raise ValueError("invalid key/socket CAD dimensions for recovery")

    endpoints_key = np.asarray([
        [0., 0., rear_z, 1.],
        [0., 0., tip_z, 1.],
    ], dtype=np.float64)
    endpoints_robot = (key @ endpoints_key.T).T[:, :3]
    endpoints_socket = (
        np.linalg.inv(socket) @ np.c_[endpoints_robot, np.ones(2)].T
    ).T[:, :3]
    start, end = endpoints_socket
    delta = end - start

    if abs(delta[2]) < 1e-12:
        z_interval = ((0., 1.) if bottom_z <= start[2] <= rim_z else None)
    else:
        values = sorted(((bottom_z - start[2]) / delta[2],
                         (rim_z - start[2]) / delta[2]))
        lo, hi = max(0., values[0]), min(1., values[1])
        z_interval = ((lo, hi) if lo <= hi else None)

    minimum_radius = None
    closest_fraction = None
    if z_interval is not None:
        lo, hi = z_interval
        planar_start = start[:2]
        planar_delta = delta[:2]
        denom = float(planar_delta @ planar_delta)
        unconstrained = (lo if denom < 1e-18 else
                         -float(planar_start @ planar_delta) / denom)
        closest_fraction = float(np.clip(unconstrained, lo, hi))
        closest = planar_start + closest_fraction * planar_delta
        minimum_radius = float(np.linalg.norm(closest))

    intersects = (minimum_radius is not None and
                  minimum_radius <= radius + 1e-12)
    return {
        "schema": "precision_insertion_recovery_bore_occupancy_v1",
        "intersects_bore": bool(intersects),
        "key_endpoints_socket_m": endpoints_socket.tolist(),
        "bore_z_interval_m": [bottom_z, rim_z],
        "bore_radius_m": radius,
        "minimum_centerline_radius_m": minimum_radius,
        "closest_segment_fraction": closest_fraction,
        "scope": "recovery_route_only_not_insertion_success_label",
    }
