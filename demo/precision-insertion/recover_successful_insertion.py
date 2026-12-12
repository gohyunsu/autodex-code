#!/usr/bin/env python3
"""Extract a key left in the socket by one completed saved attempt.

This is a recovery entry point for an attempt that was run before
``--extract-after-success`` was enabled.  It does not invent a Cartesian
shortcut.  The arm approaches the key by reversing that attempt's already
executed socket-release paths, closes the Robotiq on the exposed key, then
reverses the executed insertion, XY correction, transfer and lift paths.  At
the original pickup pose it opens the jaws and reverses the saved pickup
approach back to clear view.

Without ``--execute`` the script only verifies and writes the assembled path
bundle.  A future normal live run should use ``--extract-after-success`` so
the same route is planned before insertion rather than reconstructed later.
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


def _write_new(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _path(value, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if (result.ndim != 2 or result.shape[1] != 8 or len(result) < 2 or
            not np.isfinite(result).all()):
        raise ValueError(f"{name} is not a finite FR3/Robotiq path")
    return result.copy()


def _bridge(start: np.ndarray, end: np.ndarray, *, held_q: float) -> np.ndarray:
    """Join measured path endpoints at the stock 5 mrad sampling scale."""
    delta = float(np.max(np.abs(end[:7] - start[:7])))
    count = max(2, int(np.ceil(delta / 0.005)) + 1)
    result = np.linspace(start, end, count, dtype=np.float64)
    result[:, 7] = float(held_q)
    return result


def _concatenate(parts: list[np.ndarray]) -> np.ndarray:
    return np.concatenate([
        part if index == 0 else part[1:]
        for index, part in enumerate(parts)
    ])


def _assemble(
    attempt_dir: Path, *, require_saved_success: bool = True,
) -> tuple[dict, dict[str, np.ndarray]]:
    from autodex.utils.robot_config import FR3_CLEAR_VIEW
    from precision_insertion.corrected_hold_recovery import (
        _executed_xy, _source_archive,
    )
    from precision_insertion.guarded_axial_handoff import (
        verify_guarded_axial_handoff,
    )
    from precision_insertion.saved_preflight import verify_saved_passing_trial
    from precision_insertion.socket_release import verify_socket_release_plan
    from precision_insertion.zerodex_franka_integration import (
        load_zerodex_clear_view,
    )

    robot_config = os.environ.get("PRECISION_ROBOT_CONFIG")
    if robot_config:
        # Normal ZeroDex startup performs this same in-place profile binding
        # before it verifies release/recovery paths.  This standalone tool
        # must do so as well; otherwise the verifier sees AutoDex's unrelated
        # compile-time clear-view constant.
        FR3_CLEAR_VIEW[:] = load_zerodex_clear_view(Path(robot_config))

    attempt = attempt_dir.expanduser().resolve()
    result = json.loads((attempt / "result.json").read_text(encoding="utf-8"))
    labels = result.get("labels")
    if require_saved_success and (
            result.get("success") is not True or
            not isinstance(labels, dict) or
            labels.get("insertion_success") is not True or
            result.get("failure_code") is not None):
        raise ValueError("recovery needs a saved successful insertion attempt")
    release_report_path = attempt / "socket_release_plan" / "report.json"
    release, release_paths = verify_socket_release_plan(release_report_path)
    if release.get("attempt_id") != result.get("episode_id"):
        raise ValueError("release plan and successful attempt differ")
    handoff_path = Path(release["handoff"]["path"]).resolve()
    if _sha(handoff_path) != release["handoff"]["sha256"]:
        raise ValueError("saved axial handoff changed")
    handoff = verify_guarded_axial_handoff(handoff_path)
    axial_archive = Path(handoff["trajectory_archive_path"]).resolve()
    if _sha(axial_archive) != handoff["trajectory_archive_sha256"]:
        raise ValueError("saved axial trajectory changed")
    with np.load(axial_archive, allow_pickle=False) as saved:
        axial = _path(saved["axial"], "axial insertion")

    binding = json.loads(
        (attempt / "preflight_binding.json").read_text(encoding="utf-8"))
    preflight_report = Path(binding["preflight_report"]).resolve()
    if _sha(preflight_report) != binding["preflight_report_sha256"]:
        raise ValueError("saved pickup preflight changed")
    verify_saved_passing_trial(preflight_report)
    preflight = json.loads(preflight_report.read_text(encoding="utf-8"))
    pickup_archive = preflight_report.parent / preflight["artifacts"][
        "planned_trajectories"]
    if _sha(pickup_archive) != preflight["artifacts"][
            "planned_trajectories_sha256"]:
        raise ValueError("saved pickup trajectory changed")
    with np.load(pickup_archive, allow_pickle=False) as saved:
        pickup = _path(saved["pickup_approach"], "pickup approach")

    attempt_id = release["attempt_id"]
    xy, xy_sources = _executed_xy(attempt, attempt_id)
    lift, lift_source = _source_archive(
        attempt / "measured_lift_preflights" / "000" / "report.json",
        "lift", attempt_id)
    transfer, transfer_source = _source_archive(
        attempt / "postlift_preflights" / "000" / "report.json",
        "transfer", attempt_id)
    lift = _path(lift, "measured lift")
    transfer = _path(transfer, "post-lift transfer")

    approach_clear_to_preinsert = _path(
        release_paths["retract"][::-1], "clear-to-preinsert approach")
    approach_preinsert_to_depth = _path(
        release_paths["axial_exit"][::-1], "open axial approach")
    held_axial_withdrawal = axial[::-1].copy()
    held_q = float(axial[-1, 7])

    held_sources = [held_axial_withdrawal]
    previous = held_axial_withdrawal[-1]
    named_sources: list[tuple[str, np.ndarray]] = [
        *[(f"xy_{index}", _path(path, f"executed XY {index}"))
          for index, path in reversed(list(enumerate(xy)))],
        ("transfer", transfer),
        ("lift", lift),
    ]
    boundary_gaps = {}
    for name, source in named_sources:
        reverse = source[::-1].copy()
        reverse[:, 7] = held_q
        gap = float(np.max(np.abs(previous[:7] - reverse[0, :7])))
        boundary_gaps[f"to_reverse_{name}"] = gap
        held_sources.extend((_bridge(previous, reverse[0], held_q=held_q),
                             reverse))
        previous = reverse[-1]
    held_return = _concatenate(held_sources)

    open_pickup = pickup[::-1].copy()
    open_pickup[:, 7] = 0.0
    open_start = held_return[-1].copy()
    open_start[7] = 0.0
    boundary_gaps["to_reverse_pickup"] = float(np.max(np.abs(
        open_start[:7] - open_pickup[0, :7])))
    open_retract = _concatenate([
        _bridge(open_start, open_pickup[0], held_q=0.0), open_pickup])

    paths = {
        "approach_clear_to_preinsert": approach_clear_to_preinsert,
        "approach_preinsert_to_depth": approach_preinsert_to_depth,
        "held_axial_withdrawal": held_axial_withdrawal,
        "held_return_to_table": held_return,
        "open_retract_to_clear": open_retract,
    }
    record = {
        "schema": "precision_insertion_saved_success_recovery_plan_v1",
        "attempt_id": attempt_id,
        "candidate_id": release["candidate_id"],
        "end_effector": release["end_effector"],
        "sources": {
            "release": {"path": str(release_report_path),
                        "sha256": _sha(release_report_path)},
            "axial_handoff": {"path": str(handoff_path),
                              "sha256": _sha(handoff_path)},
            "pickup_preflight": {"path": str(preflight_report),
                                 "sha256": _sha(preflight_report)},
            "xy": xy_sources,
            "transfer": transfer_source,
            "lift": lift_source,
        },
        "sample_counts": {name: len(path) for name, path in paths.items()},
        "arm_boundary_max_abs_rad": boundary_gaps,
        "held_q": held_q,
        "scope": "exact_saved_path_reversal_with_short_feedback_endpoint_joins",
    }
    return record, paths


def _write_plan(attempt: Path, record: dict,
                paths: dict[str, np.ndarray]) -> Path:
    folder = attempt / "successful_key_extraction_recovery_plan"
    if folder.exists():
        report = folder / "report.json"
        if not report.is_file():
            raise FileExistsError(f"incomplete extraction plan exists: {folder}")
        return report
    folder.mkdir()
    archive = folder / "paths.npz"
    np.savez_compressed(archive, **paths)
    record = {**record, "paths": {"path": str(archive),
                                  "sha256": _sha(archive)}}
    report = folder / "report.json"
    _write_new(report, record)
    return report


def _execute(attempt: Path, report_path: Path,
             paths: dict[str, np.ndarray]) -> Path:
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
        object_safety_speed_scale=0.6,
    )
    started_path = attempt / "successful_key_extraction_recovery_started.json"
    output_path = attempt / "successful_key_extraction_recovery_execution.json"
    failure_path = attempt / "successful_key_extraction_recovery_failure.json"
    if any(path.exists() for path in (started_path, output_path, failure_path)):
        raise FileExistsError("saved-success extraction was already requested")
    phase = "verify_clear_view"
    try:
        arm_state = executor.arm.get_data()
        current = np.asarray(arm_state["qpos"], dtype=np.float64)[:7]
        hand_state = executor.hand.get_data()
        start_error = float(np.max(np.abs(
            current - paths["approach_clear_to_preinsert"][0, :7])))
        if start_error > 0.02:
            raise RuntimeError(
                "FR3 is not at this attempt's saved clear-view endpoint "
                f"(max error {start_error:.6f} rad)")
        if int(hand_state.get("object_state", -1)) not in (0, 3):
            raise RuntimeError("Robotiq is not open before extraction")
        _write_new(started_path, {
            "schema": "precision_insertion_saved_success_recovery_started_v1",
            "attempt_id": json.loads(report_path.read_text())["attempt_id"],
            "plan": {"path": str(report_path), "sha256": _sha(report_path)},
            "clear_view_start_error_max_rad": start_error,
            "started_at_s": time.time(),
        })

        def follow(path: np.ndarray) -> None:
            actions = np.asarray([
                executor._convert(row[7:]) for row in path],
                dtype=np.float64)
            executor.follow_joint_trajectory(path, hand_traj=actions)

        executor._holding_object = False
        phase = "approach_preinsert"
        follow(paths["approach_clear_to_preinsert"])
        phase = "approach_inserted_key"
        follow(paths["approach_preinsert_to_depth"])
        phase = "close_on_exposed_key"
        grasp_q = np.asarray(executor._close_parallel_gripper(), dtype=float)
        executor._holding_object = True

        held_axial = paths["held_axial_withdrawal"].copy()
        held_return = paths["held_return_to_table"].copy()
        held_axial[:, 7] = float(grasp_q[0])
        held_return[:, 7] = float(grasp_q[0])
        phase = "withdraw_key"
        follow(held_axial)
        phase = "return_key_to_table"
        follow(held_return)
        phase = "release_at_original_pose"
        executor.release(None, open_to_init=True)
        phase = "clear_view"
        follow(paths["open_retract_to_clear"])
        stopped = executor.stop_and_acknowledge()
        final = executor.arm.get_data()
        record = {
            "schema": "precision_insertion_saved_success_recovery_execution_v1",
            "status": "key_returned_to_original_tabletop_pose_and_clear_view",
            "plan": {"path": str(report_path), "sha256": _sha(report_path)},
            "grasp_q": grasp_q.tolist(),
            "final_arm_q": np.asarray(final["qpos"], dtype=float).tolist(),
            "stop_acknowledgement": stopped,
            "completed_at_s": time.time(),
            "scope": "measured_motion_completion_not_visual_key_landing_label",
        }
        _write_new(output_path, record)
        return output_path
    except Exception as exc:
        try:
            stopped = executor.stop_and_acknowledge()
        except Exception as stop_exc:
            stopped = {"acknowledged": False, "error": str(stop_exc)}
        _write_new(failure_path, {
            "phase": phase, "error_type": type(exc).__name__,
            "error": str(exc), "stop_acknowledgement": stopped,
        })
        raise
    finally:
        executor.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("attempt_dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    attempt = args.attempt_dir.expanduser().resolve()
    record, paths = _assemble(attempt)
    report = _write_plan(attempt, record, paths)
    print(f"[extraction] verified plan: {report}", flush=True)
    print("[extraction] arm boundary gaps (rad): " + json.dumps(
        record["arm_boundary_max_abs_rad"], sort_keys=True), flush=True)
    if args.execute:
        result = _execute(attempt, report, paths)
        print(f"[extraction] completed: {result}", flush=True)
    else:
        print("[extraction] plan-only; pass --execute to move", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
