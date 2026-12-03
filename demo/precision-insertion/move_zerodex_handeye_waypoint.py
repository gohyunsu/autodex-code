#!/usr/bin/env python3
"""Move the FR3 to one saved ZeroDex hand-eye joint waypoint."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from paradex.io.robot_controller.franka_controller import FrankaController


def _emit(**values: object) -> None:
    print(json.dumps(values, sort_keys=True), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory_session", type=Path, nargs="?")
    parser.add_argument("--waypoint", type=int, default=0)
    parser.add_argument("--qpos", type=float, nargs=7,
                        help="verified seven-joint target; bypasses trajectory I/O")
    parser.add_argument("--daemon-host", default="127.0.0.1")
    parser.add_argument("--command-port", type=int, default=5555)
    parser.add_argument("--state-port", type=int, default=5556)
    parser.add_argument("--joint-speed-rad-s", type=float, default=0.1)
    parser.add_argument("--control-dt-s", type=float, default=0.02)
    parser.add_argument("--position-gain", type=float, default=2.0)
    parser.add_argument("--converge-s", type=float, default=0.75)
    args = parser.parse_args()

    if args.qpos is not None:
        target = np.asarray(args.qpos, dtype=np.float64)
        trajectory_path = "verified_qpos_argument"
    else:
        if args.trajectory_session is None:
            parser.error("provide trajectory_session or --qpos")
        trajectory_path = (
            args.trajectory_session.resolve() / "trajectory_qpos.npy")
        qposes = np.load(trajectory_path).astype(np.float64)
        if qposes.ndim != 2 or qposes.shape[1] != 7:
            raise ValueError(f"expected (N, 7) trajectory: {trajectory_path}")
        if not 0 <= args.waypoint < len(qposes):
            raise ValueError(f"waypoint must be in [0, {len(qposes) - 1}]")
        target = qposes[args.waypoint]
    if args.joint_speed_rad_s <= 0 or args.control_dt_s <= 0:
        raise ValueError("joint speed and control period must be positive")

    robot = FrankaController(
        args.daemon_host,
        command_port=args.command_port,
        state_port=args.state_port,
    )
    state = robot.get_data()
    if state is None:
        raise RuntimeError("Franka daemon did not publish a state")
    start = np.asarray(state["qpos"], dtype=np.float64)
    delta = target - start
    extent = float(np.max(np.abs(delta)))
    duration = max(
        5.0 * args.control_dt_s,
        1.875 * extent / args.joint_speed_rad_s,
    )
    validity_ms = max(100, int(np.ceil(4.0 * args.control_dt_s * 1000.0)))
    _emit(
        event="move_start",
        trajectory=str(trajectory_path),
        waypoint=args.waypoint,
        start_qpos=start.tolist(),
        target_qpos=target.tolist(),
        planned_duration_s=duration,
        max_abs_delta_rad=extent,
    )

    started = time.monotonic()
    last_progress = -5.0
    try:
        while True:
            tick = time.monotonic()
            elapsed = tick - started
            u = min(1.0, elapsed / duration)
            blend = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
            blend_rate = (
                30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4
            ) / duration
            reference = start + blend * delta
            feedforward = blend_rate * delta
            measured = np.asarray(robot.get_data()["qpos"], dtype=np.float64)
            velocity = feedforward + args.position_gain * (reference - measured)
            peak = float(np.max(np.abs(velocity)))
            if peak > args.joint_speed_rad_s:
                velocity *= args.joint_speed_rad_s / peak
            response = robot.set_joint_velocity(velocity, duration_ms=validity_ms)
            if response.get("type") == "error":
                raise RuntimeError(f"joint velocity stream failed: {response}")
            if elapsed - last_progress >= 5.0:
                _emit(event="move_progress", elapsed_s=elapsed, progress=u)
                last_progress = elapsed
            if u >= 1.0:
                break
            time.sleep(max(0.0, args.control_dt_s - (time.monotonic() - tick)))

        converge_until = time.monotonic() + args.converge_s
        while time.monotonic() < converge_until:
            tick = time.monotonic()
            measured = np.asarray(robot.get_data()["qpos"], dtype=np.float64)
            velocity = args.position_gain * (target - measured)
            peak = float(np.max(np.abs(velocity)))
            if peak > args.joint_speed_rad_s:
                velocity *= args.joint_speed_rad_s / peak
            response = robot.set_joint_velocity(velocity, duration_ms=validity_ms)
            if response.get("type") == "error":
                raise RuntimeError(f"joint velocity convergence failed: {response}")
            time.sleep(max(0.0, args.control_dt_s - (time.monotonic() - tick)))
    finally:
        robot.set_joint_velocity(np.zeros(7), duration_ms=100)
        time.sleep(0.08)
        response = robot.stop_streaming()
        if response.get("type") == "error":
            _emit(event="stop_error", response=response)

    final = np.asarray(robot.get_data()["qpos"], dtype=np.float64)
    _emit(
        event="move_complete",
        elapsed_s=time.monotonic() - started,
        final_qpos=final.tolist(),
        max_abs_error_rad=float(np.max(np.abs(target - final))),
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
