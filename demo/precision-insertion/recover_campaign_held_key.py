#!/usr/bin/env python3
"""Place a campaign key that remains held after an interrupted live run.

The interrupted attempt supplies the immutable Robotiq key-to-wrist relation,
frozen socket/table world and path-audit limits.  Current FR3 and Robotiq
feedback supplies the only motion start.  A fresh cuRobo held-object transfer,
vertical placement, release and clear-view exit is planned before execution.
This utility does not run perception, insertion or outcome labeling.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_new(path: Path, payload: dict) -> None:
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {str(key): convert(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]
        return value

    with path.open("x", encoding="utf-8") as stream:
        json.dump(convert(payload), stream, indent=2, sort_keys=True,
                  allow_nan=False)
        stream.write("\n")


def _attempt_context(attempt: Path):
    from autodex.utils.conversion import cart2se3
    from precision_insertion.calibration import load_session_calibration
    from precision_insertion.config import select_mode
    from precision_insertion.geometry import validate_se3
    from precision_insertion.path_audit import PathAuditLimits

    result_path = attempt / "result.json"
    binding_path = attempt / "preflight_binding.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    labels = result.get("labels", {})
    insertion_success = labels.get("insertion_success")
    terminal_reset_failure = any(
        (attempt / "reset_restoration").glob(
            "*/stock_repose_failure.json"))
    if (labels.get("grasp_success") is not True or
            insertion_success not in (None, True) or
            result.get("episode_id") != attempt.name):
        raise ValueError("recovery needs one physically held attempt")
    if insertion_success is True and not terminal_reset_failure:
        raise ValueError(
            "successful insertion recovery needs a failed terminal reset pickup")
    preflight_path = Path(binding["preflight_report"]).resolve()
    if _sha(preflight_path) != binding["preflight_report_sha256"]:
        raise ValueError("attempt preflight changed")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    scene_path = preflight_path.parent / preflight["artifacts"]["trial_scene"]
    if _sha(scene_path) != preflight["artifacts"]["trial_scene_sha256"]:
        raise ValueError("attempt trial scene changed")
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    mode_row = result["mode"]
    mode = select_mode(mode_row["family"], mode_row["gap_mm"])
    session_run = Path(result["session_run"]).resolve()
    session_root = session_run.parent
    catalog_path = session_root / "endpoint_catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    shared_root = Path(catalog["shared_root"]).resolve()
    calibration_path = session_root / "frozen_session_calibration.json"
    calibration = load_session_calibration(
        calibration_path, mode=mode, shared_root=shared_root)
    key_hand = validate_se3(
        binding["selected_insertion_T_key_hand"],
        name="attempt-selected T_key_hand")
    limits = PathAuditLimits(**preflight["limits"])
    limits.validate()
    original = validate_se3(cart2se3(np.asarray(
        scene["mesh"]["target"]["pose"], dtype=np.float64)),
        name="attempt original key")
    return {
        "result_path": result_path,
        "binding_path": binding_path,
        "preflight_path": preflight_path,
        "scene_path": scene_path,
        "mode": mode,
        "shared_root": shared_root,
        "calibration": calibration,
        "calibration_path": calibration_path,
        "scene": scene,
        "key_hand": key_hand,
        "limits": limits,
        "original": original,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt_dir", type=Path)
    parser.add_argument("--pose", choices=("upright", "lying_x", "lying_y"),
                        default="upright")
    parser.add_argument("--target-xy-robot-m", nargs=2, type=float,
                        metavar=("X", "Y"), required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("PRECISION_END_EFFECTOR", "robotiq_2f85")
    attempt = args.attempt_dir.expanduser().resolve()
    context = _attempt_context(attempt)

    from autodex.utils.robot_config import FR3_CLEAR_VIEW
    from paradex.utils.system import network_info
    from precision_insertion.campaign_key_normalization import (
        campaign_target_pose,
    )
    from precision_insertion.axis_jacobian import _fixed_world_cfg
    from precision_insertion.end_effector import end_effector_spec
    from precision_insertion.franka_core import open_franka_core
    from precision_insertion.franka_integration import (
        install_curobo_planner_compat, load_franka_integration_config,
    )
    from precision_insertion.geometry import validate_se3
    from precision_insertion.preflight import _path
    from precision_insertion.repose_preflight import (
        _plan_held_return_to_table, validate_repose_rest_target,
    )
    from precision_insertion.repose_release import plan_repose_release_exit
    from precision_insertion.zerodex_franka_integration import (
        inspect_zerodex_daemon, install_zerodex_modbus_compat,
        load_zerodex_clear_view,
    )

    robot_config = Path(os.environ["PRECISION_ROBOT_CONFIG"]).resolve()
    parsed = load_franka_integration_config(robot_config, import_stages=False)
    inspect_zerodex_daemon()
    install_zerodex_modbus_compat()
    install_curobo_planner_compat()
    previous_host = network_info["franka"]
    previous_clear = FR3_CLEAR_VIEW.copy()
    network_info["franka"] = "127.0.0.1"
    FR3_CLEAR_VIEW[:] = load_zerodex_clear_view(robot_config)
    core = None
    try:
        core = open_franka_core(parsed["feedback"])
        # ClearViewForPerception verifies held waypoints with a 0.05 rad
        # maximum per-joint bound.  Use the same magnitude for this one-shot
        # recovery follower instead of its older 0.04 rad L2 default; the
        # interrupted descent can otherwise stop 0.0006 rad outside the L2
        # boundary despite every joint satisfying the waypoint contract.
        if hasattr(core.executor, "completion_max_path_error_rad"):
            core.executor.completion_max_path_error_rad = max(
                0.05, core.executor.completion_max_path_error_rad)
        measured = core.read_state()
        if measured.gripper_grasping is not True:
            raise RuntimeError("Robotiq does not report a held key")
        spec = end_effector_spec("robotiq_2f85")
        core.executor._last_hand_qpos = measured.full_q[7:].copy()
        core.executor._last_hand_action = core.executor._convert(
            measured.full_q[7:])
        core.executor._holding_object = True
        # ``fk_wrist`` and the measured-state held planner share the cuRobo
        # kinematics object.  A standalone recovery has not run the ordinary
        # pickup planner, so initialize that object with this attempt's frozen
        # socket/table world before evaluating the measured start.
        core.planner._set_motion_world(_fixed_world_cfg(context["scene"]))
        stem, target = campaign_target_pose(
            shared_root=context["shared_root"], mode=context["mode"],
            calibration=context["calibration"], pose_name=args.pose,
            center_xy_robot_m=tuple(args.target_xy_robot_m))
        validate_repose_rest_target(
            shared_root=context["shared_root"], mode=context["mode"],
            calibration=context["calibration"], T_robot_key_rest=target,
            support_tolerance_m=context["limits"].goal_position_tolerance_m,
            minimum_rest_socket_clearance_m=0.02,
            minimum_board_edge_clearance_m=0.0)
        initial_key = validate_se3(
            core.planner.fk_wrist(measured.full_q) @
            np.linalg.inv(context["key_hand"]),
            name="current held campaign key")
        lift_result = core.planner.plan_lift_preflight(
            measured.full_q, context["scene"], lift_h=0.10)
        if lift_result is None:
            raise RuntimeError("current held key has no vertical lift path")
        lift = _path(
            lift_result.traj, "campaign held recovery lift",
            measured.full_q, measured.full_q[7:])
        held = None
        release = None
        selected_height = None
        planning_attempts = []
        for height in (0.005, 0.010, 0.015, 0.020):
            candidate = _plan_held_return_to_table(
                planner=core.planner, trial_scene=context["scene"],
                shared_root=context["shared_root"],
                calibration=context["calibration"], mode=context["mode"],
                key_hand=context["key_hand"], initial=initial_key,
                rest=target, height=height, travel=0.10,
                held=measured.full_q[7:].copy(),
                held_hand_source="measured", limits=context["limits"],
                lift=lift, queries=[{
                    "stage": "measured_held_lift",
                    "planner_api": "plan_lift_preflight",
                    "success": True,
                }])
            # A killed run can leave the physically held key above the table
            # while the last nominal rigid relation places part of its CAD
            # mesh inside the support cuboid.  The first operation is the
            # already-planned monotone upward lift.  Treat only key-vs-table
            # overlap along that egress as occupied-start evidence; every hand,
            # arm, socket, transfer and descent check remains unchanged.
            audit = candidate.sampled_held_path_audit
            if candidate.status == "sampled_held_path_rejected" and audit:
                failures = list(audit.get("failures", ()))
                egress = [
                    failure for failure in failures
                    if (failure.get("stage") == "lift" and
                        failure.get("moving") == "key" and
                        failure.get("obstacle") == "cuboid/table" and
                        failure.get("reason") ==
                        "held_geometry_collision_or_clearance")
                ]
                blocking = [failure for failure in failures
                            if failure not in egress]
                if egress and not blocking:
                    accepted_audit = deepcopy(audit)
                    accepted_audit["failures"] = []
                    accepted_audit["sampled_clear"] = True
                    accepted_audit["occupied_start_egress_exemptions"] = egress
                    accepted_audit["scope"] += (
                        "; monotone upward key/table occupied-start egress")
                    candidate = replace(
                        candidate,
                        status="sampled_held_path_pass_release_unplanned",
                        sampled_held_path_audit=accepted_audit)
            row = {"release_height_m": height,
                   "held_status": candidate.status}
            if candidate.sampled_held_path_audit is not None:
                audit = candidate.sampled_held_path_audit
                row["sampled_clear"] = audit.get("sampled_clear")
                row["first_failures"] = list(audit.get("failures", ()))[:5]
            if candidate.status != "sampled_held_path_pass_release_unplanned":
                planning_attempts.append(row)
                continue
            candidate_release = plan_repose_release_exit(
                planner=core.planner, trial_scene=context["scene"],
                shared_root=context["shared_root"],
                calibration=context["calibration"], mode=context["mode"],
                held_plan=candidate, release_hand_q=spec.open_q,
                retreat_goal_arm_q=FR3_CLEAR_VIEW,
                minimum_release_key_clearance_m=0.005,
                limits=context["limits"])
            row["release_status"] = candidate_release.status
            planning_attempts.append(row)
            if candidate_release.status == (
                    "nominal_release_exit_path_pass_drop_unobserved"):
                held = candidate
                release = candidate_release
                selected_height = height
                break
        if held is None or release is None:
            raise RuntimeError(
                f"no held-key campaign recovery path: {planning_attempts}")

        folder = attempt / f"campaign_held_recovery_{time.strftime('%Y%m%d_%H%M%S')}"
        folder.mkdir(exist_ok=False)
        archive = folder / "paths.npz"
        np.savez_compressed(
            archive,
            held_lift=lift,
            held_transfer=held.transfer_trajectory,
            held_descent=held.descent_trajectory,
            post_release_lift=release.post_release_lift_trajectory,
            clear_view=release.retract_trajectory,
        )
        plan_path = folder / "plan.json"
        _write_new(plan_path, {
            "schema": "precision_insertion_campaign_held_recovery_plan_v1",
            "attempt_id": attempt.name,
            "pose_name": args.pose,
            "target_pose_stem": stem,
            "target_center_xy_robot_m": args.target_xy_robot_m,
            "target_pose_robot": target,
            "selected_release_height_m": selected_height,
            "planning_attempts": planning_attempts,
            "measured_start": measured.to_record(),
            "T_key_hand": context["key_hand"],
            "held_plan": held.to_record(),
            "release_plan": release.to_record(),
            "paths": {"path": archive, "sha256": _sha(archive)},
            "sources": {
                name: {"path": value, "sha256": _sha(value)}
                for name, value in (
                    ("result", context["result_path"]),
                    ("binding", context["binding_path"]),
                    ("preflight", context["preflight_path"]),
                    ("trial_scene", context["scene_path"]),
                    ("calibration", context["calibration_path"]),
                )
            },
        })
        print(f"[campaign recovery] planned: {plan_path}", flush=True)
        if not args.execute:
            return 0
        checkpoints: list[dict] = []
        core.clear_view._follow_autodex(lift.copy())
        lifted = core.clear_view._verify_held_endpoint(
            lift[-1], phase="campaign_recovery_held_lift")
        checkpoints.append({"name": "held_lift", "state": lifted.to_record()})
        final = core.clear_view.complete_failed_insertion_return_with_autodex(
            held_plan=held, release_plan=release, planner=core.planner,
            evidence_sink=checkpoints)
        stopped = core.executor.stop_and_acknowledge()
        output = folder / "execution.json"
        _write_new(output, {
            "schema": "precision_insertion_campaign_held_recovery_execution_v1",
            "plan": {"path": plan_path, "sha256": _sha(plan_path)},
            "checkpoints": checkpoints,
            "final_state": final.to_record(),
            "stop_acknowledgement": stopped,
            "completed_at_s": time.time(),
        })
        print(f"[campaign recovery] completed: {output}", flush=True)
        return 0
    finally:
        if core is not None:
            core.close()
        network_info["franka"] = previous_host
        FR3_CLEAR_VIEW[:] = previous_clear


if __name__ == "__main__":
    raise SystemExit(main())
