#!/usr/bin/env python3
"""Return a Robotiq-held key after an interrupted pre-insertion hold.

The recovery uses only paths that this attempt already executed.  It undoes
the recorded same-trial corrections, transfer and lift in reverse order,
opens at the original pickup pose, then reverses the pickup approach.  It is
intended for a process failure after correction but before axial insertion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_new(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _path(value, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if (result.ndim != 2 or result.shape[1] != 8 or len(result) < 2 or
            not np.isfinite(result).all()):
        raise ValueError(f"{name} is not a finite FR3/Robotiq path")
    return result.copy()


def _source(report_path: Path, name: str, attempt_id: str) -> tuple[np.ndarray, dict]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    archive = report_path.parent / report.get("planned_trajectories", "")
    if (report.get("attempt_id") != attempt_id or not archive.is_file() or
            _sha(archive) != report.get("planned_trajectories_sha256")):
        raise ValueError(f"{name} source differs from this attempt")
    with np.load(archive, allow_pickle=False) as arrays:
        result = _path(arrays[name], name)
    return result, {"report": str(report_path),
                    "report_sha256": _sha(report_path),
                    "trajectory": str(archive),
                    "trajectory_sha256": _sha(archive)}


def _pickup(attempt: Path) -> tuple[np.ndarray, dict]:
    binding_path = attempt / "preflight_binding.json"
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    report_path = Path(binding["preflight_report"]).resolve()
    if _sha(report_path) != binding["preflight_report_sha256"]:
        raise ValueError("pickup preflight changed")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    archive = report_path.parent / report["artifacts"]["planned_trajectories"]
    if _sha(archive) != report["artifacts"]["planned_trajectories_sha256"]:
        raise ValueError("pickup trajectory changed")
    with np.load(archive, allow_pickle=False) as arrays:
        pickup = _path(arrays["pickup_approach"], "pickup approach")
    return pickup, {"binding": str(binding_path),
                    "binding_sha256": _sha(binding_path),
                    "report": str(report_path),
                    "report_sha256": _sha(report_path),
                    "trajectory": str(archive),
                    "trajectory_sha256": _sha(archive)}


def _join(parts: list[np.ndarray]) -> np.ndarray:
    joined = [parts[0]]
    for part in parts[1:]:
        if not np.allclose(joined[-1][-1, :7], part[0, :7], atol=0.02, rtol=0):
            raise ValueError("saved executed paths do not join")
        joined.append(part[1:])
    return np.concatenate(joined)


def _assemble(attempt: Path) -> tuple[dict, dict[str, np.ndarray]]:
    from precision_insertion.corrected_hold_recovery import _executed_xy

    result = json.loads((attempt / "result.json").read_text(encoding="utf-8"))
    attempt_id = result["episode_id"]
    if (result.get("status") not in {
            "in_progress", "planning_stopped_before_insertion"} or
            result.get("labels", {}).get("preinsert_reached") is not True or
            result.get("labels", {}).get("insertion_success") is not None):
        raise ValueError("recovery needs an interrupted pre-insertion attempt")
    pickup, pickup_ref = _pickup(attempt)
    lift, lift_ref = _source(
        attempt / "measured_lift_preflights/000/report.json", "lift", attempt_id)
    transfer, transfer_ref = _source(
        attempt / "postlift_preflights/000/report.json", "transfer", attempt_id)
    shifts, shift_refs = _executed_xy(attempt, attempt_id)
    held_parts = [path[::-1].copy() for path in reversed(shifts)]
    held_parts.extend((transfer[::-1].copy(), lift[::-1].copy()))
    held_return = _join(held_parts)
    open_retract = pickup[::-1].copy()
    record = {
        "schema": "precision_insertion_interrupted_preinsert_recovery_plan_v1",
        "attempt_id": attempt_id,
        "candidate_id": result["candidate_id"],
        "sources": {"pickup": pickup_ref, "lift": lift_ref,
                    "transfer": transfer_ref, "xy": shift_refs},
        "sample_counts": {"held_return": len(held_return),
                          "open_retract": len(open_retract)},
        "scope": "exact_executed_path_reversal_before_insertion",
    }
    return record, {"held_return": held_return, "open_retract": open_retract}


def _execute(attempt: Path, report_path: Path,
             paths: dict[str, np.ndarray], *, speed: float) -> Path:
    from paradex.utils.system import network_info
    from precision_insertion.assets import selected_robot_urdf
    from precision_insertion.franka_completion_checked import (
        completion_checked_franka_class,
    )
    from precision_insertion.mount_geometry import link8_to_hand

    network_info["franka"] = "127.0.0.1"
    executor = completion_checked_franka_class()(
        hand_name="robotiq_2f85",
        ee_to_hand=link8_to_hand(selected_robot_urdf()),
        object_safety_speed_scale=speed,
    )
    folder = attempt / "interrupted_preinsert_recovery"
    started = folder / "started.json"
    output = folder / "execution.json"
    failure = folder / "failure.json"
    phase = "verify_held_endpoint"
    try:
        state = executor.arm.get_data()
        current = np.asarray(state["qpos"], dtype=np.float64)[:7]
        hand = executor.hand.get_data()
        start_error = float(np.max(np.abs(current - paths["held_return"][0, :7])))
        if start_error > 0.02:
            raise RuntimeError(
                f"robot is not at the last executed correction ({start_error:.6f} rad)")
        if int(hand.get("object_state", -1)) != 2:
            raise RuntimeError("Robotiq does not report a held object")
        grasp_q = float(np.asarray(hand["qpos"], dtype=np.float64)[0])
        held = paths["held_return"].copy()
        held[:, 7] = grasp_q
        opened = paths["open_retract"].copy()
        opened[:, 7] = 0.0
        _write_new(started, {
            "schema": "precision_insertion_interrupted_preinsert_recovery_started_v1",
            "plan": {"path": str(report_path), "sha256": _sha(report_path)},
            "start_error_max_rad": start_error, "grasp_q": grasp_q,
            "started_at_s": time.time(),
        })
        executor._last_hand_qpos = np.asarray([grasp_q], dtype=np.float64)
        executor._last_hand_action = executor._last_hand_qpos.copy()
        executor._holding_object = True
        phase = "reverse_correction_transfer_lift"
        executor._follow(held, speed=speed)
        phase = "release_at_original_pickup"
        executor._move_hand(np.asarray([0.0], dtype=np.float64))
        executor._holding_object = False
        phase = "reverse_pickup_approach"
        executor._follow(opened, speed=speed)
        stopped = executor.stop_and_acknowledge()
        final = executor.arm.get_data()
        payload = {
            "schema": "precision_insertion_interrupted_preinsert_recovery_execution_v1",
            "status": "key_returned_to_original_tabletop_pose_and_clear_view",
            "plan": {"path": str(report_path), "sha256": _sha(report_path)},
            "grasp_q": grasp_q,
            "final_arm_q": np.asarray(final["qpos"], dtype=float).tolist(),
            "stop_acknowledgement": stopped, "completed_at_s": time.time(),
        }
        _write_new(output, payload)
        return output
    except Exception as exc:
        try:
            stopped = executor.stop_and_acknowledge()
        except Exception as stop_exc:
            stopped = {"acknowledged": False, "error": str(stop_exc)}
        _write_new(failure, {"phase": phase, "error_type": type(exc).__name__,
                             "error": str(exc), "stop_acknowledgement": stopped})
        raise
    finally:
        executor.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("attempt_dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--speed", type=float, default=0.8)
    args = parser.parse_args()
    attempt = args.attempt_dir.expanduser().resolve()
    folder = attempt / "interrupted_preinsert_recovery"
    report = folder / "report.json"
    archive = folder / "paths.npz"
    if folder.exists():
        saved = json.loads(report.read_text(encoding="utf-8"))
        if (_sha(archive) != saved.get("paths", {}).get("sha256") or
                saved.get("schema") !=
                "precision_insertion_interrupted_preinsert_recovery_plan_v1"):
            raise ValueError("existing recovery plan is incomplete or changed")
        with np.load(archive, allow_pickle=False) as arrays:
            paths = {name: _path(arrays[name], name) for name in arrays.files}
    else:
        record, paths = _assemble(attempt)
        folder.mkdir(exist_ok=False)
        np.savez_compressed(archive, **paths)
        record["paths"] = {"path": str(archive), "sha256": _sha(archive)}
        _write_new(report, record)
    print(f"[recovery] verified plan: {report}", flush=True)
    if args.execute:
        print(f"[recovery] completed: {_execute(attempt, report, paths, speed=args.speed)}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
