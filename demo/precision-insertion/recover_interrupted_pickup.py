#!/usr/bin/env python3
"""Return an interrupted Robotiq pickup through its saved executed path.

This utility accepts one pipeline trajectory archive, finds the closest point
on the already executed pickup/lift/transfer/axial path, and returns through
that same path before opening the gripper at the pickup pose.  It does not
plan a new shortcut.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectory_archive", type=Path)
    parser.add_argument("--max-start-error-rad", type=float, default=0.01)
    parser.add_argument(
        "--pickup-only", action="store_true",
        help="recover a squeeze that stopped before the held lift began")
    parser.add_argument(
        "--auto-from-path", action="store_true",
        help="recover from the closest saved held-path waypoint, or no-op "
             "after opening when the gripper holds no object")
    return parser


def _held_segments(archive) -> list[tuple[str, np.ndarray]]:
    result = []
    for name in ("held_lift", "transfer", "axial"):
        if name not in archive.files:
            continue
        path = np.asarray(archive[name], dtype=np.float64)
        if (path.ndim != 2 or path.shape[1] < 7 or not np.all(np.isfinite(path))
                or len(path) == 0):
            raise ValueError(f"archive has malformed {name} trajectory")
        result.append((name, path))
    if not result:
        raise ValueError("archive has no held-key trajectory")
    return result


def _nearest_held_waypoint(
        current_q: np.ndarray,
        segments: list[tuple[str, np.ndarray]]) -> tuple[int, int, float]:
    best: tuple[int, int, float] | None = None
    for segment_index, (_name, path) in enumerate(segments):
        errors = np.linalg.norm(path[:, :7] - current_q[None, :], axis=1)
        waypoint = int(np.argmin(errors))
        candidate = (segment_index, waypoint, float(errors[waypoint]))
        if best is None or candidate[2] < best[2]:
            best = candidate
    assert best is not None
    return best


def main() -> int:
    args = _parser().parse_args()
    archive = np.load(args.trajectory_archive.expanduser().resolve())
    pickup = np.asarray(archive["pickup_approach"], dtype=np.float64)
    if args.pickup_only and args.auto_from_path:
        raise ValueError("--pickup-only and --auto-from-path are exclusive")
    if args.pickup_only:
        lift = None
        held_hand = None
        if (pickup.ndim != 2 or pickup.shape[1] < 7 or
                not np.all(np.isfinite(pickup))):
            raise ValueError("archive does not contain one finite Robotiq pickup")
    elif not args.auto_from_path:
        lift = np.asarray(archive["held_lift"], dtype=np.float64)
        held_hand = np.asarray(archive["held_hand_q"], dtype=np.float64)
        if (pickup.ndim != 2 or lift.ndim != 2 or
                pickup.shape[1] < 7 or lift.shape[1] < 7 or
                held_hand.shape != (1,) or
                not all(np.all(np.isfinite(item))
                        for item in (pickup, lift, held_hand)) or
                not np.allclose(pickup[-1, :7], lift[0, :7], atol=1e-8)):
            raise ValueError(
                "archive does not contain one joined Robotiq pickup/lift")
    else:
        lift = None
        held_hand = None
        if (pickup.ndim != 2 or pickup.shape[1] < 7 or
                not np.all(np.isfinite(pickup))):
            raise ValueError("archive does not contain one finite Robotiq pickup")
        segments = _held_segments(archive)

    from paradex.utils.system import network_info

    network_info["franka"] = "127.0.0.1"
    from precision_insertion.assets import selected_robot_urdf
    from precision_insertion.franka_completion_checked import (
        completion_checked_franka_class,
    )
    from precision_insertion.mount_geometry import link8_to_hand

    executor = completion_checked_franka_class()(
        hand_name="robotiq_2f85",
        ee_to_hand=link8_to_hand(selected_robot_urdf()),
        object_safety_speed_scale=0.6,
    )
    try:
        executor.follow_tol = 0.002
        state = executor.arm.get_data()
        current = np.asarray(state["qpos"], dtype=np.float64)[:7]
        hand_state = executor.hand.get_data()
        if args.auto_from_path and int(hand_state.get("object_state", 0)) != 2:
            print("[recovery] Robotiq holds no object; ensure it is open",
                  flush=True)
            executor._move_hand(np.asarray([0.0], dtype=np.float64))
            return 0

        if args.auto_from_path:
            segment_index, waypoint, start_error = _nearest_held_waypoint(
                current, segments)
            start_name = segments[segment_index][0]
        else:
            start_q = pickup[-1, :7] if args.pickup_only else lift[-1, :7]
            start_error = float(np.linalg.norm(current - start_q))
            start_name = "pickup" if args.pickup_only else "held_lift"
        if start_error > args.max_start_error_rad:
            raise RuntimeError(
                "FR3 is not on the archived recovery path "
                f"(nearest={start_name}, L2 error {start_error:.6f} rad)")
        if int(hand_state.get("object_state", 0)) != 2:
            raise RuntimeError("Robotiq does not report a held object")

        executor._last_hand_qpos = np.asarray(
            hand_state["qpos"], dtype=np.float64).copy()
        executor._last_hand_action = executor._last_hand_qpos.copy()
        executor._holding_object = True
        if args.auto_from_path:
            print(f"[recovery] reverse from {start_name}[{waypoint}]; "
                  f"start error={start_error:.6f} rad", flush=True)
            for index in range(segment_index, -1, -1):
                path = segments[index][1]
                prefix = path[:waypoint + 1] if index == segment_index else path
                executor._follow(prefix[::-1, :7], speed=0.6)
        elif lift is not None:
            print(f"[recovery] reverse lift; start error={start_error:.6f} rad",
                  flush=True)
            executor._follow(lift[::-1, :7], speed=0.6)
        else:
            print(f"[recovery] squeeze endpoint; start error={start_error:.6f} rad",
                  flush=True)

        print("[recovery] open Robotiq at the archived pickup pose", flush=True)
        executor._move_hand(np.asarray([0.0], dtype=np.float64))
        executor._holding_object = False

        print("[recovery] reverse pickup approach", flush=True)
        executor._follow(pickup[::-1, :7], speed=0.6)
        print("[recovery] complete", flush=True)
        return 0
    finally:
        executor.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
