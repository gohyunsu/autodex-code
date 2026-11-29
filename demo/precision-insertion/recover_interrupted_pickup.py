#!/usr/bin/env python3
"""Return an interrupted Robotiq pickup through its saved executed path.

This utility is intentionally narrow: it accepts one pipeline trajectory
archive, verifies that the physical FR3 is still at the saved lift endpoint
and that the Robotiq reports object contact, then reverses the saved lift and
pickup-approach paths.  It does not plan a new shortcut.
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
    return parser


def main() -> int:
    args = _parser().parse_args()
    archive = np.load(args.trajectory_archive.expanduser().resolve())
    pickup = np.asarray(archive["pickup_approach"], dtype=np.float64)
    if args.pickup_only:
        lift = None
        held_hand = None
        if (pickup.ndim != 2 or pickup.shape[1] < 7 or
                not np.all(np.isfinite(pickup))):
            raise ValueError("archive does not contain one finite Robotiq pickup")
    else:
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
        start_q = pickup[-1, :7] if args.pickup_only else lift[-1, :7]
        start_error = float(np.linalg.norm(current - start_q))
        hand_state = executor.hand.get_data()
        if start_error > args.max_start_error_rad:
            raise RuntimeError(
                "FR3 is not at the archived recovery start "
                f"(L2 error {start_error:.6f} rad)")
        if int(hand_state.get("object_state", 0)) != 2:
            raise RuntimeError("Robotiq does not report a held object")

        executor._last_hand_qpos = np.asarray(
            hand_state["qpos"], dtype=np.float64).copy()
        executor._last_hand_action = executor._last_hand_qpos.copy()
        executor._holding_object = True
        if lift is not None:
            print(f"[recovery] reverse lift; start error={start_error:.6f} rad",
                  flush=True)
            executor._follow(lift[::-1], speed=0.6)
        else:
            print(f"[recovery] squeeze endpoint; start error={start_error:.6f} rad",
                  flush=True)

        print("[recovery] open Robotiq at the archived pickup pose", flush=True)
        executor._move_hand(np.asarray([0.0], dtype=np.float64))
        executor._holding_object = False

        print("[recovery] reverse pickup approach", flush=True)
        executor._follow(pickup[::-1], speed=0.6)
        print("[recovery] complete", flush=True)
        return 0
    finally:
        executor.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
