"""Bind a saved 20 mm axial path to the selected insertion executor.

The active cylinder path uses stock FR3 force stop and reverse-axis ascent.
The earlier external guarded-controller contract remains available for
historical/offline callers. Neither execution result measures physical key
penetration or sets a task-success label.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Callable

import numpy as np

from .guarded_axial_handoff import verify_guarded_axial_handoff
from .observed_retry_axial_handoff import verify_observed_retry_axial_handoff
from .guarded_contact import GuardedContactLimits
from .end_effector import end_effector_spec
from .insertion_checkpoint import _metric_record
from .lift_execution import (
    LiftExecutionLimits as GuardedInsertionExecutionLimits,
    _verify_controller_commissioning, _write_new,
)
from .live_robot_state import LiveRobotState
from .pickup_execution import _reject_known_stock_follower
from .session_runner import SessionRunner
from .stock_force_insertion import (
    FrankaForceStopInsertionAdapter, validate_force_limit_action,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _wall_time() -> float:
    return time.time()


def _verify_contact_commissioning(
    *, path: Path, adapter, limits: GuardedInsertionExecutionLimits,
    contact_limits: GuardedContactLimits, now_s: float,
) -> dict:
    """Require a reviewed contact/force test of the exact controller binary."""
    source = Path(path).expanduser().resolve()
    record = json.loads(source.read_text(encoding="utf-8"))
    binary = Path(adapter.daemon_binary_path).expanduser().resolve()
    tests = (
        "force_limit_test_passed", "contact_abort_test_passed",
        "sample_gap_abort_test_passed", "terminal_hold_test_passed",
    )
    if (not isinstance(record, dict) or
            record.get("schema") !=
            "precision_insertion_contact_controller_commissioning_v1" or
            not isinstance(record.get("reviewed_by"), str) or
            not record["reviewed_by"].strip() or
            any(record.get(name) is not True for name in tests) or
            not binary.is_file() or
            record.get("daemon_binary_path") != str(binary) or
            record.get("daemon_binary_sha256") != _sha(binary) or
            record.get("contact_limits") != asdict(contact_limits)):
        raise ValueError("guarded controller has no matching contact review")
    tested = record.get("tested_at_s")
    if (type(tested) not in (float, int) or not math.isfinite(tested) or
            tested > now_s or
            now_s - tested > limits.max_commissioning_record_age_s):
        raise ValueError("guarded contact review is stale")
    return {"path": str(source), "sha256": _sha(source),
            "daemon_binary_sha256": _sha(binary)}


def execute_bound_guarded_insertion(
    *, runner: SessionRunner, adapter, handoff_report_path: Path,
    pre_state: LiveRobotState,
    read_post_state: Callable[[], LiveRobotState],
    limits: GuardedInsertionExecutionLimits,
    contact_limits: GuardedContactLimits,
    watchdog_commissioning_path: Path,
    contact_commissioning_path: Path,
    motion_interlock: Callable[[], bool],
    enable_robot_motion: bool = False,
    observed_xy_retry: bool = False,
    force_limit_action: str = "retreat",
    moving_socket_controller=None,
) -> dict:
    """Run one bound axial stroke; never infer physical key insertion.

    Cylinder live mode injects the stock force-stop adapter. The historical
    external adapter contract remains for callers that explicitly supply it.
    An exception after command onset leaves an exclusive failure marker and
    requires recovery from measured state.
    """
    limits.validate()
    if (not isinstance(runner, SessionRunner) or
            type(observed_xy_retry) is not bool or
            runner.current_decision().action != (
                "await_retry_execution_and_observation" if observed_xy_retry
                else "await_guarded_insertion_and_observation") or
            not isinstance(pre_state, LiveRobotState) or
            not callable(read_post_state) or
            not callable(motion_interlock) or
            not (callable(getattr(adapter, "follow_guarded_insertion", None)) or
                 callable(getattr(adapter, "follow_stock_force_insertion", None))) or
            not callable(getattr(adapter, "stop_and_acknowledge", None))):
        raise ValueError("guarded insertion needs an observed hold and safe adapter")
    stock_force = callable(getattr(adapter, "follow_stock_force_insertion", None))
    force_action = validate_force_limit_action(force_limit_action)
    if not stock_force and force_action != "retreat":
        raise ValueError(
            "release_and_continue is implemented only by the stock force follower")
    if not stock_force:
        contact_limits.validate(family=runner.mode.family)
        _reject_known_stock_follower(adapter)
    attempt = runner.active_attempt
    attempt_dir = runner._attempt_dir
    if (attempt is None or attempt_dir is None or
            attempt.labels.get("grasp_success") is not True or
            attempt.labels.get("preinsert_reached") is not True or
            attempt.labels.get("insertion_success") is not (
                False if observed_xy_retry else None) or
            (observed_xy_retry and (not attempt._pending_retry or
                not attempt.events or
                attempt.events[-1].get("stage") != "xy_retry")) or
            attempt.failure_code is not None):
        raise ValueError("guarded insertion needs a successful observed arrival")
    report_path = Path(handoff_report_path).expanduser().resolve()
    handoff_root = (attempt_dir / (
        "observed_retry_axial_handoffs" if observed_xy_retry
        else "guarded_axial_handoffs")).resolve()
    if (not report_path.is_relative_to(handoff_root) or
            report_path.name != "report.json"):
        raise ValueError("guarded handoff is outside this attempt")
    handoff = (verify_observed_retry_axial_handoff(report_path)
               if observed_xy_retry else
               verify_guarded_axial_handoff(report_path))
    if (handoff["attempt_id"] != attempt.attempt_id or
            handoff["candidate_id"] != attempt.candidate_id or
            handoff["session_calibration_sha256"] != runner.session_sha256 or
            handoff["mode"]["family"] != runner.mode.family):
        raise ValueError("guarded path is not bound to this observed attempt")
    if observed_xy_retry:
        runner.verify_current_preflight_evidence()
        if (attempt.events[-1].get("evidence_refs", {}).get(
                "live_preflight") != handoff["xy_preflight_report_path"] or
                attempt.events[-1].get("value") !=
                json.loads(Path(handoff["xy_preflight_report_path"])
                           .read_text(encoding="utf-8"))["choice_id"]):
            raise ValueError("guarded retry uses another pending XY choice")
    elif (handoff["postlift_report_path"] !=
            str(runner._postlift_report_path) or
            handoff["preinsert_report_path"] !=
            str(runner._preinsert_report_path)):
        raise ValueError("guarded first insertion uses another hold")
    archive_path = Path(handoff["trajectory_archive_path"])
    if _sha(archive_path) != handoff["trajectory_archive_sha256"]:
        raise ValueError("guarded axial archive changed after handoff verification")
    with np.load(archive_path, allow_pickle=False) as archive:
        axial = np.asarray(archive["axial"], dtype=np.float64)
    spec = end_effector_spec(pre_state.end_effector)
    if (handoff.get("end_effector", spec.name) != spec.name or
            axial.shape != (handoff["axial_sample_count"], spec.full_dof) or
            not np.all(np.isfinite(axial)) or
            not np.array_equal(axial[0], handoff["axial_start_q"]) or
            not np.array_equal(axial[-1], handoff["axial_end_q"])):
        raise ValueError("guarded axial archive differs from handoff")
    prefix = ("observed_retry_guarded_insertion" if observed_xy_retry else
              "guarded_insertion")
    output = attempt_dir / f"{prefix}_execution.json"
    started_path = attempt_dir / f"{prefix}_started.json"
    failure_path = attempt_dir / f"{prefix}_failure.json"
    if any(path.exists() for path in (output, started_path, failure_path)):
        raise FileExistsError("this attempt already started guarded insertion")
    if stock_force:
        # read_state() already returned measured feedback. The stock FR3
        # follower owns path tracking; another start-pose/timestamp threshold
        # here can reject its own accepted transfer endpoint.
        return _execute_stock_force_stroke(
            runner=runner, adapter=adapter, handoff=handoff,
            report_path=report_path, axial=axial, pre_state=pre_state,
            read_post_state=read_post_state, limits=limits,
            output=output, started_path=started_path, failure_path=failure_path,
            motion_interlock=motion_interlock,
            enable_robot_motion=enable_robot_motion,
            force_limit_action=force_action,
            moving_socket_controller=moving_socket_controller)
    if moving_socket_controller is not None:
        raise ValueError("moving-socket descent requires the stock force adapter")
    pre_state.validate(
        max_arm_hand_skew_s=limits.max_arm_hand_skew_s,
        max_hand_command_error_raw=limits.max_hand_command_error_raw,
        max_arm_velocity_rad_s=limits.max_arm_velocity_rad_s)
    now = _wall_time()
    if (pre_state.sample_timestamp_s <= handoff["decision_timestamp_s"] or
            pre_state.sample_timestamp_s > now or
            np.max(np.abs(pre_state.full_q[:spec.arm_dof] - axial[0, :spec.arm_dof])) >
            limits.max_start_joint_error_rad):
        raise ValueError("fresh held state differs from the axial handoff")
    watchdog = _verify_controller_commissioning(
        path=watchdog_commissioning_path, adapter=adapter,
        limits=limits, now_s=now)
    contact = _verify_contact_commissioning(
        path=contact_commissioning_path, adapter=adapter,
        limits=limits, contact_limits=contact_limits, now_s=now)
    if enable_robot_motion is not True or motion_interlock() is not True:
        raise PermissionError("contact stroke needs an explicit live interlock")
    base = {
        "schema": "precision_insertion_guarded_motion_boundary_v1",
        "attempt_id": attempt.attempt_id,
        "candidate_id": attempt.candidate_id,
        "session_calibration_sha256": runner.session_sha256,
        "axial_handoff": {"path": str(report_path), "sha256": _sha(report_path)},
        "trajectory_archive_sha256": handoff["trajectory_archive_sha256"],
        "watchdog_commissioning": watchdog,
        "contact_commissioning": contact,
        "pre_state": pre_state.to_record(),
        "scope": "external_guarded_contact_not_physical_key_depth_or_task_success",
        "robot_ready": False,
    }
    _write_new(started_path, {**base, "status": "command_requested",
                              "requested_at_s": _wall_time()})
    base["started_marker_sha256"] = _sha(started_path)
    try:
        result = adapter.follow_guarded_insertion(
            axial.copy(), handoff_sha256=base["axial_handoff"]["sha256"],
            trajectory_archive_sha256=handoff["trajectory_archive_sha256"],
            contact_limits=asdict(contact_limits),
            expected_hand_raw=pre_state.hand_raw_measured.copy(),
            max_duration_s=limits.max_execution_duration_s)
        if (not isinstance(result, dict) or
                result.get("schema") !=
                "precision_insertion_external_guarded_result_v1" or
                result.get("terminal_hold_acknowledged") is not True or
                type(result.get("safety_abort")) is not bool or
                result.get("handoff_sha256") !=
                base["axial_handoff"]["sha256"] or
                result.get("trajectory_archive_sha256") !=
                handoff["trajectory_archive_sha256"]):
            raise RuntimeError("guarded controller lacks a bound terminal hold")
        metric_raw = result.get("metric_record_path")
        if not isinstance(metric_raw, str):
            raise RuntimeError("guarded controller lacks a metric record")
        metric_path = Path(metric_raw).expanduser().resolve()
        if (not Path(metric_raw).is_absolute() or
                not metric_path.is_file() or
                result.get("metric_record_sha256") != _sha(metric_path)):
            raise RuntimeError("guarded controller metric record changed")
        metric, begun, completed = _metric_record(
            metric_path, attempt_id=attempt.attempt_id,
            candidate_id=attempt.candidate_id,
            session_calibration_sha256=runner.session_sha256)
        requested = json.loads(started_path.read_text(
            encoding="utf-8"))["requested_at_s"]
        if (metric["schema"] != "precision_insertion_guarded_execution_v2" or
                metric["axial_handoff"] != base["axial_handoff"] or
                result.get("started_at_s") != begun or
                result.get("completed_at_s") != completed or
                result["safety_abort"] is not
                metric["measurement"]["safety_abort"] or
                not requested <= begun < completed <= _wall_time() or
                completed - begun > limits.max_execution_duration_s):
            raise RuntimeError("guarded result differs from replayed contact record")
        post = read_post_state()
        if not isinstance(post, LiveRobotState):
            raise RuntimeError("guarded stroke has no measured terminal state")
        post.validate(
            max_arm_hand_skew_s=limits.max_arm_hand_skew_s,
            max_hand_command_error_raw=limits.max_hand_command_error_raw,
            max_arm_velocity_rad_s=limits.max_arm_velocity_rad_s)
        now = _wall_time()
        if (post.sample_timestamp_s < begun or
                post.sample_timestamp_s > now or
                now - post.sample_timestamp_s > limits.max_end_state_age_s or
                (not result["safety_abort"] and
                 float(np.max(np.abs(post.full_q[:spec.arm_dof] - axial[-1, :spec.arm_dof]))) >
                 limits.max_end_joint_error_rad)):
            raise RuntimeError("measured terminal hold differs from contact result")
        record = {
            **base, "started_at_s": begun, "completed_at_s": completed,
            "safety_abort": result["safety_abort"],
            "grasp_held": metric["measurement"]["grasp_held"],
            "metric_record": {"path": str(metric_path),
                              "sha256": _sha(metric_path)},
            "post_state": post.to_record(),
            "controller_result": result,
        }
        _write_new(output, record)
    except Exception as exc:
        try:
            stop_ack = adapter.stop_and_acknowledge()
        except Exception as stop_exc:
            stop_ack = {"acknowledged": False, "error": str(stop_exc)}
        _write_new(failure_path, {
            **base, "status": "execution_or_feedback_failed",
            "error_type": type(exc).__name__, "error": str(exc),
            "stop_acknowledgement": stop_ack,
            "robot_state_after_failure": "unknown_requires_supervised_recovery",
        })
        raise
    return record


def _execute_stock_force_stroke(
    *, runner: SessionRunner, adapter, handoff: dict, report_path: Path,
    axial: np.ndarray, pre_state: LiveRobotState,
    read_post_state: Callable[[], LiveRobotState],
    limits: GuardedInsertionExecutionLimits, output: Path,
    started_path: Path, failure_path: Path,
    motion_interlock: Callable[[], bool], enable_robot_motion: bool,
    force_limit_action: str,
    moving_socket_controller=None,
) -> dict:
    """Use stock force stop with an explicit verification/experiment action."""
    spec = end_effector_spec(pre_state.end_effector)
    if enable_robot_motion is not True or motion_interlock() is not True:
        raise PermissionError("stock insertion needs the enabled motion interlock")
    attempt = runner.active_attempt
    binding = {"path": str(report_path), "sha256": _sha(report_path)}
    base = {
        "attempt_id": attempt.attempt_id,
        "candidate_id": attempt.candidate_id,
        "session_calibration_sha256": runner.session_sha256,
        "axial_handoff": binding,
        "trajectory_archive_sha256": handoff["trajectory_archive_sha256"],
        "pre_state": pre_state.to_record(),
        "scope": (
            "stock_force_stop_then_reverse_not_physical_key_depth"
            if force_limit_action == "retreat" else
            "stock_force_stop_then_release_pending_not_task_success"),
        "force_limit_action": force_limit_action,
        "robot_ready": False,
    }
    _write_new(started_path, {
        **base, "schema": "precision_insertion_stock_force_started_v1",
        "requested_at_s": _wall_time()})
    try:
        if moving_socket_controller is None:
            result = adapter.follow_stock_force_insertion(
                axial.copy(),
                baseline_force_robot_n=pre_state.wrench[:3].copy(),
                force_axis_robot=np.asarray(
                    runner.calibration.socket_pose_robot, dtype=np.float64)[:3, 2],
                force_limit_action=force_limit_action)
        else:
            result = moving_socket_controller.run(
                adapter, force_limit_action=force_limit_action)
            final_path = Path(
                result["moving_socket_final_handoff_path"]).expanduser().resolve()
            final_handoff = verify_guarded_axial_handoff(final_path)
            if (final_handoff["attempt_id"] != attempt.attempt_id or
                    final_handoff["candidate_id"] != attempt.candidate_id or
                    final_handoff["session_calibration_sha256"] !=
                    runner.session_sha256):
                raise RuntimeError(
                    "moving socket controller returned another axial handoff")
            base["moving_socket_initial_axial_handoff"] = binding
            base["axial_handoff"] = {
                "path": str(final_path), "sha256": _sha(final_path)}
            base["trajectory_archive_sha256"] = final_handoff[
                "trajectory_archive_sha256"]
        expected_retreat = bool(
            isinstance(result, dict) and
            result.get("safety_abort") is True and
            force_limit_action == "retreat")
        if (not isinstance(result, dict) or
                result.get("schema") !=
                "precision_insertion_stock_force_result_v1" or
                type(result.get("safety_abort")) is not bool or
                result.get("force_limit_exceeded") is not
                result.get("safety_abort") or
                result.get("force_limit_action") != force_limit_action or
                result.get("terminal_hold_acknowledged") is not True or
                result.get("retreat_completed") is not expected_retreat or
                np.asarray(result.get("terminal_arm_q"), dtype=np.float64).shape !=
                (spec.arm_dof,) or
                not started_path.is_file()):
            raise RuntimeError(
                "stock force follower lacks the requested contact response")
        post = read_post_state()
        if not isinstance(post, LiveRobotState):
            raise RuntimeError("stock force follower lacks measured end state")
        completed = float(result["completed_at_s"])
        if type(adapter) is not FrankaForceStopInsertionAdapter:
            post.validate(
                max_arm_hand_skew_s=limits.max_arm_hand_skew_s,
                max_hand_command_error_raw=limits.max_hand_command_error_raw,
                max_arm_velocity_rad_s=limits.max_arm_velocity_rad_s)
            if (post.sample_timestamp_s < float(result["started_at_s"]) or
                    _wall_time() - post.sample_timestamp_s >
                    limits.max_end_state_age_s or
                    np.max(np.abs(post.full_q[:spec.arm_dof] -
                                  np.asarray(result["terminal_arm_q"],
                                             dtype=np.float64))) >
                    limits.max_end_joint_error_rad):
                raise RuntimeError(
                    "stock force result differs from measured stopped pose")
        metric_path = output.with_name("stock_force_metric.json")
        metric = {
            **base, "schema": "precision_insertion_stock_force_execution_v1",
            "started_at_s": result["started_at_s"],
            "completed_at_s": completed,
            "measurement": {
                "key_depth_interval_m": None, "key_depth_source": None,
                "alignment_within_limits": None,
                "safety_abort": result["safety_abort"],
                "grasp_held": True,
            },
            "grasp_held_scope": "measured_hand_motor_hold_not_key_presence",
            "post_state": post.to_record(),
            "stock_result": result,
        }
        _write_new(metric_path, metric)
        force_quality_path = output.with_name("insertion_force_quality.json")
        terminal_force_limit = bool(result["force_limit_exceeded"])
        force_limit_encountered = bool(
            terminal_force_limit or
            result.get("moving_socket_force_limit_encountered", False))
        force_quality = {
            "schema": "precision_insertion_force_quality_v1",
            "attempt_id": attempt.attempt_id,
            "candidate_id": attempt.candidate_id,
            "session_calibration_sha256": runner.session_sha256,
            "criterion": result["force_metric"],
            "threshold_n": result["force_threshold_n"],
            "force_limit_exceeded": force_limit_encountered,
            "terminal_force_limit_exceeded": terminal_force_limit,
            "smooth_insertion": not force_limit_encountered,
            "force_retry_count": int(result.get(
                "moving_socket_force_retry_count", 0)),
            "contact_force_increment_axis_n": result.get(
                "contact_force_increment_axis_n"),
            "force_limit_action": force_limit_action,
            "insertion_success": None,
            "insertion_success_source": (
                "separate_final_clear_view_label_or_later_manual_review"),
            "metric_record": {"path": str(metric_path),
                              "sha256": _sha(metric_path)},
            "scope": (
                "binary_force_process_quality_separate_from_task_outcome"),
        }
        _write_new(force_quality_path, force_quality)
        withdrawal = None
        if result["safety_abort"] and result["retreat_completed"]:
            withdrawal = output.with_name("stock_force_withdrawal.json")
            _write_new(withdrawal, {
                "schema": "precision_insertion_guarded_withdrawal_v1",
                "attempt_id": attempt.attempt_id,
                "candidate_id": attempt.candidate_id,
                "status": "withdrawn_to_preinsert_hold",
                "source": "stock_franka_force_stop_follow",
                "started_at_s": result["started_at_s"],
                "completed_at_s": completed,
                "key_still_held": True,
                "key_still_held_scope": "preinsert_visual_and_measured_hand_hold",
                "safety_abort": True,
                "metric_record": {"path": str(metric_path),
                                  "sha256": _sha(metric_path)},
                "post_state": post.to_record(),
            })
        record = {
            **base, "schema": "precision_insertion_stock_force_boundary_v1",
            "started_at_s": result["started_at_s"],
            "completed_at_s": completed,
            "safety_abort": result["safety_abort"],
            "grasp_held": True,
            "retreat_completed": result["retreat_completed"],
            "force_limit_exceeded": result["force_limit_exceeded"],
            "force_limit_encountered_during_descent": bool(
                result.get("moving_socket_force_limit_encountered", False)),
            "force_retry_count": int(result.get(
                "moving_socket_force_retry_count", 0)),
            "force_limit_action": force_limit_action,
            "force_quality_record": {"path": str(force_quality_path),
                                     "sha256": _sha(force_quality_path)},
            "metric_record": {"path": str(metric_path),
                              "sha256": _sha(metric_path)},
            "withdrawal_record_path": (str(withdrawal) if withdrawal else None),
            "post_state": post.to_record(),
        }
        _write_new(output, record)
        return record
    except Exception as exc:
        try:
            stop_ack = adapter.stop_and_acknowledge()
        except Exception as stop_exc:
            stop_ack = {"acknowledged": False, "error": str(stop_exc)}
        _write_new(failure_path, {
            **base, "schema": "precision_insertion_stock_force_failure_v1",
            "error_type": type(exc).__name__, "error": str(exc),
            "stop_acknowledgement": stop_ack,
            "robot_state_after_failure": "unknown_requires_recovery",
        })
        raise
