"""Bind a failed insertion's held-key return plan to external execution.

The plan is read-only until a commissioned controller independently executes
it. The controller log is evidence for ordering and provenance, not proof that
the key landed where expected; a fresh AutoDex key capture supplies that.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np
from autodex.utils.robot_config import FR3_CLEAR_VIEW, XARM_CLEAR_VIEW

from .end_effector import full_dof_end_effector_spec
from .live_robot_state import LiveRobotState
from .repose_preflight import ReposeHeldPreflight
from .repose_release import ReposeReleasePreflight


PHASES = (
    "axial_withdrawal", "held_transfer", "held_descent", "release_open",
    "post_release_lift", "post_release_retract",
)
TRANSFER_RETURN_PHASES = PHASES[1:]
SOURCES = frozenset({
    "trajectory_feedback", "hand_feedback", "guarded_controller", "safety",
})
STOCK_SOURCE = "stock_autodex_franka_executor"
STOCK_CHECKPOINTS = (
    "withdrawn_hold", "held_transfer", "held_descent", "release_open",
    "post_release_lift", "post_release_retract",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source(path: Path) -> dict:
    raw = Path(path).expanduser()
    resolved = raw.resolve()
    if not raw.is_absolute() or not resolved.is_file():
        raise FileNotFoundError(f"failed-return source is missing: {raw}")
    return {"path": str(resolved), "sha256": _sha(resolved)}


def _finite(value, label: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"invalid failed-return {label}")
    return float(value)


def write_failed_return_plan(
    *, output_dir: Path, attempt_id: str, candidate_id: str,
    session_calibration_sha256: str, catalog_sha256: str,
    withdrawal_evidence_path: Path | None = None,
    transfer_evidence_path: Path | None = None,
    postlift_report_path: Path,
    withdrawn_state: LiveRobotState,
    held: ReposeHeldPreflight, release: ReposeReleasePreflight,
) -> Path:
    """Save exact planned motions and sources without claiming execution."""
    if (not attempt_id or not candidate_id or
            len(session_calibration_sha256) != 64 or
            len(catalog_sha256) != 64 or
            held.status != "sampled_held_path_pass_release_unplanned" or
            release.status !=
            "nominal_release_exit_path_pass_drop_unobserved" or
            not isinstance(held.sampled_held_path_audit, dict) or
            held.sampled_held_path_audit.get("sampled_clear") is not True or
            not isinstance(release.release_geometry_audit, dict) or
            release.release_geometry_audit.get("sampled_clear") is not True):
        raise ValueError("failed return needs bound passing held/release plans")
    arrays = {
        "held_transfer": held.transfer_trajectory,
        "held_descent": held.descent_trajectory,
        "post_release_lift": release.post_release_lift_trajectory,
        "post_release_retract": release.retract_trajectory,
    }
    if any(value is None for value in arrays.values()):
        raise ValueError("failed return lacks a planned motion segment")
    spec = full_dof_end_effector_spec(len(withdrawn_state.full_q))
    validated = {}
    for name, value in arrays.items():
        path = np.asarray(value, dtype=np.float64)
        if (path.ndim != 2 or path.shape[1] != spec.full_dof or len(path) < 2 or
                not np.all(np.isfinite(path))):
            raise ValueError(f"failed return has malformed {name} trajectory")
        validated[name] = path.copy()
    clear_view = (XARM_CLEAR_VIEW if spec.robot_arm == "xarm" else FR3_CLEAR_VIEW)
    if (not np.allclose(validated["held_transfer"][-1],
                        validated["held_descent"][0], atol=1e-4, rtol=0) or
            not np.allclose(validated["held_descent"][-1, :spec.arm_dof],
                            validated["post_release_lift"][0, :spec.arm_dof],
                            atol=1e-4, rtol=0) or
            not np.allclose(validated["post_release_lift"][-1],
                            validated["post_release_retract"][0],
                            atol=1e-4, rtol=0) or
            not np.allclose(release.release_hand_q, spec.open_q,
                            atol=1e-8, rtol=0) or
            not np.allclose(release.retreat_goal_arm_q, clear_view,
                            atol=1e-8, rtol=0) or
            not np.allclose(validated["post_release_retract"][-1, :spec.arm_dof],
                            clear_view, atol=1e-3, rtol=0)):
        raise ValueError("failed return stages do not join continuously")
    if (not isinstance(withdrawn_state, LiveRobotState) or
            withdrawn_state.source != "robot_joint_feedback" or
            not np.allclose(validated["held_transfer"][0],
                            withdrawn_state.full_q, atol=1e-8, rtol=0)):
        raise ValueError("failed return start differs from measured withdrawal state")
    if (withdrawal_evidence_path is None) == (transfer_evidence_path is None):
        raise ValueError("failed return needs exactly one held-start source")
    transfer_origin = transfer_evidence_path is not None
    start_name = "transfer_execution" if transfer_origin else "withdrawal"
    sources = {
        start_name: _source(transfer_evidence_path if transfer_origin
                            else withdrawal_evidence_path),
        "postlift_report": _source(postlift_report_path),
    }
    start_evidence = json.loads(Path(sources[start_name]["path"]).read_text(
        encoding="utf-8"))
    if transfer_origin:
        valid_start = (
            start_evidence.get("schema") ==
            "precision_insertion_transfer_execution_v1" and
            start_evidence.get("measurement") == {
                "trajectory_complete": True, "safety_abort": False,
                "grasp_held": True})
    else:
        stock_force = (
            start_evidence.get("source") == "stock_franka_force_stop_follow")
        valid_start = (
            start_evidence.get("schema") ==
            "precision_insertion_guarded_withdrawal_v1" and
            start_evidence.get("status") == "withdrawn_to_preinsert_hold" and
            start_evidence.get("key_still_held") is True and
            start_evidence.get("safety_abort") is stock_force and
            start_evidence.get("source") in {
                "commissioned_guarded_controller",
                "stock_franka_force_stop_follow"})
    if (not valid_start or start_evidence.get("attempt_id") != attempt_id or
            start_evidence.get("candidate_id") != candidate_id):
        raise ValueError("failed return lacks this attempt's held start")
    start_completed = _finite(start_evidence.get("completed_at_s"),
                              "held start time")
    if withdrawn_state.sample_timestamp_s <= start_completed:
        raise ValueError("failed return state predates held start")
    report = json.loads(Path(sources["postlift_report"]["path"]).read_text(
        encoding="utf-8"))
    if (report.get("attempt_id") != attempt_id or
            report.get("session_calibration_sha256") !=
            session_calibration_sha256 or
            report.get("catalog_sha256") != catalog_sha256 or
            report.get("status") != "sampled_postlift_preflight_pass"):
        raise ValueError("failed return has another attempt's postlift relation")
    target = Path(output_dir).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(exist_ok=False)
    archive = target / "planned_trajectories.npz"
    np.savez_compressed(archive, **validated)
    record = {
        "schema": "precision_insertion_failed_return_plan_v1",
        "status": "nominal_failed_return_plan_pass_drop_unobserved",
        "attempt_id": attempt_id, "candidate_id": candidate_id,
        "session_calibration_sha256": session_calibration_sha256,
        "catalog_sha256": catalog_sha256,
        "end_effector": spec.name,
        "sources": sources,
        "return_origin": "transfer" if transfer_origin else "insertion",
        "held_start_completed_at_s": start_completed,
        "held_start_joint_state": withdrawn_state.to_record(),
        "held_plan": held.to_record(), "release_plan": release.to_record(),
        "planned_trajectories": archive.name,
        "planned_trajectories_sha256": _sha(archive),
        "robot_ready": False,
        "scope": "planned_return_not_execution_or_landing",
    }
    path = target / "report.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return path


def verify_failed_return_execution(
    *, path: Path, attempt_id: str, candidate_id: str,
    attempt_started_at_s: float, session_calibration_sha256: str,
    catalog_sha256: str,
) -> dict:
    """Verify ordered external feedback and unchanged planned source bytes."""
    source = Path(path).expanduser().resolve()
    row = json.loads(source.read_text(encoding="utf-8"))
    if (not isinstance(row, dict) or row.get("schema") !=
            "precision_insertion_failed_return_execution_v1" or
            row.get("source") not in {
                "commissioned_external_controller", STOCK_SOURCE} or
            row.get("attempt_id") != attempt_id or
            row.get("candidate_id") != candidate_id or
            row.get("session_calibration_sha256") !=
            session_calibration_sha256 or
            row.get("catalog_sha256") != catalog_sha256 or
            row.get("safety_abort") is not False or
            row.get("grip_loss_before_release") is not False):
        raise ValueError("failed return execution is not bound to this attempt")
    report_source = row.get("plan_report")
    if not isinstance(report_source, dict) or set(report_source) != {
            "path", "sha256"}:
        raise ValueError("failed return execution lacks a bound plan")
    report_ref = _source(Path(report_source["path"]))
    if report_ref != report_source:
        raise ValueError("failed return plan report changed")
    report = json.loads(Path(report_ref["path"]).read_text(encoding="utf-8"))
    origin = report.get("return_origin", "insertion")
    if origin not in {"insertion", "transfer"} or row.get(
            "return_origin", "insertion") != origin:
        raise ValueError("failed return origin differs from its plan")
    start_name = "transfer_execution" if origin == "transfer" else "withdrawal"
    phases_expected = (TRANSFER_RETURN_PHASES if origin == "transfer" else PHASES)
    if (report.get("schema") != "precision_insertion_failed_return_plan_v1" or
            report.get("status") !=
            "nominal_failed_return_plan_pass_drop_unobserved" or
            report.get("attempt_id") != attempt_id or
            report.get("candidate_id") != candidate_id or
            report.get("session_calibration_sha256") !=
            session_calibration_sha256 or
            report.get("catalog_sha256") != catalog_sha256 or
            report.get("robot_ready") is not False or
            report.get("held_plan", {}).get("sampled_held_path_pass") is not True or
            report.get("release_plan", {}).get("nominal_path_pass") is not True):
        raise ValueError("failed return plan is not an unchanged passing plan")
    source_files = report.get("sources")
    if not isinstance(source_files, dict) or set(source_files) != {
            start_name, "postlift_report"}:
        raise ValueError("failed return plan lacks its source evidence")
    for evidence in source_files.values():
        if not isinstance(evidence, dict) or set(evidence) != {"path", "sha256"}:
            raise ValueError("failed return plan has malformed source evidence")
        if _source(Path(evidence["path"])) != evidence:
            raise ValueError("failed return plan source changed")
    archive_name = report.get("planned_trajectories")
    if (not isinstance(archive_name, str) or
            Path(archive_name).name != archive_name):
        raise ValueError("failed return has no trajectory archive")
    archive = (Path(report_ref["path"]).parent / archive_name).resolve()
    if (not archive.is_relative_to(Path(report_ref["path"]).parent) or
            not archive.is_file() or _sha(archive) !=
            report.get("planned_trajectories_sha256")):
        raise ValueError("failed return trajectory archive changed")
    measured = report.get("held_start_joint_state",
                          report.get("withdrawn_joint_state"))
    start_completed = report.get("held_start_completed_at_s",
                                 report.get("withdrawal_completed_at_s"))
    if (not isinstance(measured, dict) or
            measured.get("schema") != "precision_insertion_live_robot_state_v1" or
            measured.get("source") != "robot_joint_feedback" or
            _finite(measured.get("sample_timestamp_s"), "joint time") <=
            _finite(start_completed, "held start time")):
        raise ValueError("failed return lacks a later measured start state")
    measured_q = np.asarray(measured.get("full_q"), dtype=float)
    spec = full_dof_end_effector_spec(len(measured_q))
    if report.get("end_effector", spec.name) != spec.name:
        raise ValueError("failed return end effector differs from feedback")
    with np.load(archive, allow_pickle=False) as paths:
        if (set(paths.files) != {
                "held_transfer", "held_descent", "post_release_lift",
                "post_release_retract"} or
                not np.allclose(paths["held_transfer"][0],
                                measured_q,
                                atol=1e-8, rtol=0)):
            raise ValueError("failed return planned start differs from feedback")
    if row["source"] == STOCK_SOURCE:
        feedback_ref = row.get("stock_feedback")
        if (not isinstance(feedback_ref, dict) or
                set(feedback_ref) != {"path", "sha256"} or
                _source(Path(feedback_ref["path"])) != feedback_ref):
            raise ValueError("stock return lacks unchanged measured feedback")
        feedback_path = Path(feedback_ref["path"])
        if (feedback_path.parent != source.parent or
                feedback_path in {source, Path(report_ref["path"]), archive}):
            raise ValueError("stock return feedback aliases a plan file")
        feedback = json.loads(feedback_path.read_text(encoding="utf-8"))
        samples = feedback.get("checkpoints")
        if (feedback.get("schema") !=
                "precision_insertion_stock_return_feedback_v1" or
                feedback.get("attempt_id") != attempt_id or
                feedback.get("plan_report_sha256") != report_ref["sha256"] or
                feedback.get("stop_acknowledgement", {}).get("acknowledged")
                is not True or
                not isinstance(samples, list) or
                [item.get("name") for item in samples
                 if isinstance(item, dict)] != list(STOCK_CHECKPOINTS)):
            raise ValueError("stock return feedback is incomplete")
        with np.load(archive, allow_pickle=False) as paths:
            expected = (
                np.asarray(measured["full_q"], dtype=float),
                np.asarray(paths["held_transfer"][-1], dtype=float),
                np.asarray(paths["held_descent"][-1], dtype=float),
                np.asarray(paths["post_release_lift"][0], dtype=float),
                np.asarray(paths["post_release_lift"][-1], dtype=float),
                np.asarray(paths["post_release_retract"][-1], dtype=float),
            )
        previous_sample = _finite(start_completed, "held start time")
        for item, endpoint in zip(samples, expected):
            state = item.get("state")
            if (not isinstance(state, dict) or state.get("schema") !=
                    "precision_insertion_live_robot_state_v1" or
                    state.get("source") != "robot_joint_feedback"):
                raise ValueError("stock return lacks measured checkpoints")
            stamp = _finite(state.get("sample_timestamp_s"), "checkpoint time")
            q = np.asarray(state.get("full_q"), dtype=float)
            if (stamp <= previous_sample or q.shape != (spec.full_dof,) or
                    not np.isfinite(q).all() or
                    np.max(np.abs(q - endpoint)) > 0.05):
                raise ValueError("stock return missed its measured checkpoint")
            previous_sample = stamp
        final_q = np.asarray(samples[-1]["state"]["full_q"], dtype=float)
        if (np.max(np.abs(final_q[spec.arm_dof:] - spec.open_q)) > 0.05 or
                np.max(np.abs(final_q[:spec.arm_dof] - (XARM_CLEAR_VIEW if spec.robot_arm == "xarm" else FR3_CLEAR_VIEW))) > 0.05 or
                row.get("hand_open_final") is not True or
                row.get("arm_clear_view_final") is not True):
            raise ValueError("stock return did not finish open at clear view")
        return {
            "path": str(source), "sha256": _sha(source),
            "release_completed_at_s": samples[3]["state"]["sample_timestamp_s"],
            "exit_completed_at_s": samples[-1]["state"]["sample_timestamp_s"],
            "plan_report": report_ref,
            "scope": "stock_measured_waypoints_plus_later_camera_landing",
        }
    phases = row.get("phases")
    if (not isinstance(phases, list) or len(phases) != len(phases_expected) or
            [item.get("name") for item in phases if isinstance(item, dict)] !=
            list(phases_expected)):
        raise ValueError("failed return needs every ordered execution phase")
    previous = _finite(attempt_started_at_s, "attempt start")
    release_at = None
    for name, item in zip(phases_expected, phases):
        started = _finite(item.get("started_at_s"), f"{name} start")
        completed = _finite(item.get("completed_at_s"), f"{name} completion")
        if (started < previous or completed <= started or
                item.get("complete") is not True or
                item.get("safety_abort") is not False or
                (name in {"axial_withdrawal", "held_transfer", "held_descent"}
                 and item.get("grasp_held") is not True) or
                (name == "release_open" and
                 item.get("hand_open_feedback") is not True)):
            raise ValueError(f"failed return {name} was not completed in order")
        if name == "release_open":
            release_at = completed
        previous = completed
    if origin == "insertion" and (phases[0]["completed_at_s"] !=
                                  start_completed):
        raise ValueError("failed return executed another guarded withdrawal")
    held_return_start = phases[0 if origin == "transfer" else 1]["started_at_s"]
    if held_return_start < measured["sample_timestamp_s"]:
        raise ValueError("held return started before its measured start state")
    evidence = row.get("source_records")
    if not isinstance(evidence, dict) or set(evidence) != SOURCES:
        raise ValueError("failed return lacks independent controller sources")
    seen = {source, Path(report_ref["path"]), archive}
    for named in source_files.values():
        seen.add(Path(named["path"]))
    for named in evidence.values():
        if not isinstance(named, dict) or set(named) != {"path", "sha256"}:
            raise ValueError("failed return controller source is malformed")
        actual = _source(Path(named["path"]))
        if actual != named or Path(actual["path"]) in seen:
            raise ValueError("failed return controller source changed or duplicated")
        seen.add(Path(actual["path"]))
    if (row.get("hand_open_final") is not True or
            row.get("arm_clear_view_final") is not True):
        raise ValueError("failed return did not confirm final clear view")
    return {
        "path": str(source), "sha256": _sha(source),
        "release_completed_at_s": release_at,
        "exit_completed_at_s": previous,
        "plan_report": report_ref,
        "scope": "external_feedback_assertions_plus_later_camera_landing",
    }
