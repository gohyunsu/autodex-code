"""Fake-adapter checks for the contact boundary; no test drives a robot."""

from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import itertools
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from precision_insertion.config import select_mode  # noqa: E402
from precision_insertion.guarded_contact import GuardedContactLimits  # noqa: E402
from precision_insertion import guarded_insertion_execution as execution  # noqa: E402
from precision_insertion import insertion_checkpoint  # noqa: E402
from precision_insertion.guarded_insertion_execution import (  # noqa: E402
    GuardedInsertionExecutionLimits, execute_bound_guarded_insertion,
)
from precision_insertion.session_runner import SessionRunner  # noqa: E402
from test_measured_lift_preflight import _state  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _Adapter:
    def __init__(self, root: Path, metric: Path):
        self.daemon_binary_path = root / "reviewed_contact_daemon"
        self.daemon_binary_path.write_bytes(b"fake-test-only-binary")
        self.metric = metric
        self.calls = 0
        self.stops = 0
        self.bad_metric_hash = False

    def follow_guarded_insertion(
        self, axial, *, handoff_sha256, trajectory_archive_sha256,
        contact_limits, expected_hand_raw, max_duration_s,
    ):
        self.calls += 1
        assert axial.shape == (2, 13)
        assert max_duration_s == .5
        assert np.all(expected_hand_raw == 600.)
        assert contact_limits["target_depth_m"] == .020
        return {
            "schema": "precision_insertion_external_guarded_result_v1",
            "terminal_hold_acknowledged": True,
            "safety_abort": False,
            "handoff_sha256": handoff_sha256,
            "trajectory_archive_sha256": trajectory_archive_sha256,
            "started_at_s": 102.33,
            "completed_at_s": 102.5,
            "metric_record_path": str(self.metric),
            "metric_record_sha256": (
                "0" * 64 if self.bad_metric_hash else _sha(self.metric)),
        }

    def stop_and_acknowledge(self):
        self.stops += 1
        return {"acknowledged": True}


def _setup(tmp_path: Path, monkeypatch):
    runner = object.__new__(SessionRunner)
    runner.mode = select_mode("cylinder", 1.)
    runner.session_sha256 = "a" * 64
    runner.calibration = SimpleNamespace(socket_pose_robot=np.eye(4))
    runner._attempt_dir = tmp_path / "attempt"
    runner._attempt_dir.mkdir()
    runner._attempt = SimpleNamespace(
        attempt_id="attempt_1", candidate_id="table/0/194",
        labels={"grasp_success": True, "preinsert_reached": True,
                "insertion_success": None},
        failure_code=None)
    monkeypatch.setattr(SessionRunner, "current_decision", lambda self:
                        SimpleNamespace(
                            action="await_guarded_insertion_and_observation"))
    runner._postlift_report_path = tmp_path / "postlift.json"
    runner._preinsert_report_path = tmp_path / "preinsert.json"
    runner._postlift_report_path.write_text("{}", encoding="utf-8")
    runner._preinsert_report_path.write_text("{}", encoding="utf-8")
    handoff_dir = runner._attempt_dir / "guarded_axial_handoffs" / "000"
    handoff_dir.mkdir(parents=True)
    handoff_report = handoff_dir / "report.json"
    handoff_report.write_text("{}", encoding="utf-8")
    measured = _state(102.0, np.full(7, .03))
    pre = _state(102.2, np.full(7, .03))
    end_arm = np.array([.04, .03, .03, .03, .03, .03, .03])
    post = _state(102.55, end_arm)
    axial = np.stack((pre.full_q, post.full_q))
    archive = tmp_path / "axial.npz"
    np.savez_compressed(archive, axial=axial)
    handoff = {
        "attempt_id": runner._attempt.attempt_id,
        "candidate_id": runner._attempt.candidate_id,
        "session_calibration_sha256": runner.session_sha256,
        "postlift_report_path": str(runner._postlift_report_path),
        "preinsert_report_path": str(runner._preinsert_report_path),
        "mode": {"family": "cylinder"},
        "trajectory_archive_path": str(archive),
        "trajectory_archive_sha256": _sha(archive),
        "axial_sample_count": 2,
        "axial_start_q": axial[0].tolist(),
        "axial_end_q": axial[-1].tolist(),
        "decision_timestamp_s": 102.1,
        "measured_start": measured.to_record(),
    }
    monkeypatch.setattr(execution, "verify_guarded_axial_handoff",
                        lambda _path: handoff)
    metric_file = tmp_path / "external_metric.json"
    metric_file.write_text("{}", encoding="utf-8")
    metric = {
        "schema": "precision_insertion_guarded_execution_v2",
        "axial_handoff": {"path": str(handoff_report),
                            "sha256": _sha(handoff_report)},
        "measurement": {"safety_abort": False, "grasp_held": True},
    }
    monkeypatch.setattr(execution, "_metric_record", lambda *_a, **_k:
                        (metric, 102.33, 102.5))
    adapter = _Adapter(tmp_path, metric_file)
    limits = GuardedInsertionExecutionLimits(
        max_start_age_s=.5, max_end_state_age_s=.5,
        max_start_joint_error_rad=.01, max_end_joint_error_rad=.01,
        max_hand_drift_raw=5., max_arm_hand_skew_s=.01,
        max_hand_command_error_raw=10., max_arm_velocity_rad_s=.01,
        max_execution_duration_s=.5, max_watchdog_command_age_s=.1,
        max_commissioning_record_age_s=1.)
    contact_limits = GuardedContactLimits(
        target_depth_m=.020, max_axial_force_n=10.,
        max_lateral_force_n=5., max_torque_nm=2.,
        max_lateral_error_m=.002, max_axis_tilt_deg=5.,
        max_yaw_error_deg=None, max_sample_age_s=.02,
        max_sample_gap_s=.03, max_duration_s=.5,
        max_depth_step_m=.005, max_depth_regression_m=.001,
        max_depth_overshoot_m=.001)
    watchdog = tmp_path / "watchdog_review.json"
    watchdog.write_text(json.dumps({
        "schema": "precision_insertion_robot_watchdog_commissioning_v1",
        "reviewed_by": "fake-test-reviewer", "tested_at_s": 102.,
        "daemon_binary_path": str(adapter.daemon_binary_path),
        "daemon_binary_sha256": _sha(adapter.daemon_binary_path),
        "command_expiry_s": .05,
        "stale_command_timeout_test_passed": True,
        "disconnect_stop_test_passed": True,
        "stop_ack_test_passed": True, "e_stop_test_passed": True,
    }), encoding="utf-8")
    contact_review = tmp_path / "contact_review.json"
    contact_review.write_text(json.dumps({
        "schema": "precision_insertion_contact_controller_commissioning_v1",
        "reviewed_by": "fake-test-reviewer", "tested_at_s": 102.,
        "daemon_binary_path": str(adapter.daemon_binary_path),
        "daemon_binary_sha256": _sha(adapter.daemon_binary_path),
        "contact_limits": asdict(contact_limits),
        "force_limit_test_passed": True,
        "contact_abort_test_passed": True,
        "sample_gap_abort_test_passed": True,
        "terminal_hold_test_passed": True,
    }), encoding="utf-8")
    clock = iter([102.3, 102.32, 102.7, 102.8])
    monkeypatch.setattr(execution, "_wall_time", lambda: next(clock))
    return dict(
        runner=runner, adapter=adapter, handoff_report_path=handoff_report,
        pre_state=pre, read_post_state=lambda: post,
        limits=limits, contact_limits=contact_limits,
        watchdog_commissioning_path=watchdog,
        contact_commissioning_path=contact_review,
        motion_interlock=lambda: True)


def test_guarded_insertion_defaults_to_no_motion(tmp_path, monkeypatch):
    args = _setup(tmp_path, monkeypatch)
    with pytest.raises(PermissionError, match="interlock"):
        execute_bound_guarded_insertion(**args)
    assert args["adapter"].calls == 0
    assert not (args["runner"]._attempt_dir /
                "guarded_insertion_started.json").exists()


def test_guarded_insertion_records_external_stroke_without_task_label(
    tmp_path, monkeypatch,
):
    args = _setup(tmp_path, monkeypatch)
    record = execute_bound_guarded_insertion(
        **args, enable_robot_motion=True)
    assert record["safety_abort"] is False
    assert record["grasp_held"] is True
    assert record["robot_ready"] is False
    assert args["runner"]._attempt.labels["insertion_success"] is None
    assert args["adapter"].calls == 1
    assert (args["runner"]._attempt_dir /
            "guarded_insertion_execution.json").is_file()


def test_guarded_insertion_accepts_fresh_endpoint_after_metric_write(
        tmp_path, monkeypatch):
    args = _setup(tmp_path, monkeypatch)
    args["read_post_state"] = lambda: _state(
        115.65, np.array([.04, .03, .03, .03, .03, .03, .03]))
    clock = iter([102.3, 102.32, 115.7, 115.8])
    monkeypatch.setattr(execution, "_wall_time", lambda: next(clock))
    record = execute_bound_guarded_insertion(
        **args, enable_robot_motion=True)
    assert record["post_state"]["sample_timestamp_s"] == 115.65
    assert args["adapter"].stops == 0


@pytest.mark.parametrize("contact", [False, True])
@pytest.mark.parametrize("sample_time", [102.64, 102.70])
@pytest.mark.parametrize("first_party_residual", [False, True])
def test_stock_force_stroke_needs_no_contact_review_and_saves_ascent(
        tmp_path, monkeypatch, contact, sample_time, first_party_residual):
    args = _setup(tmp_path, monkeypatch)
    with np.load(tmp_path / "axial.npz", allow_pickle=False) as archive:
        axial = archive["axial"]
    post_q = axial[0, :7] if contact else axial[-1, :7]
    if first_party_residual:
        post_q = post_q.copy()
        post_q[0] += .023
    args["read_post_state"] = lambda: _state(sample_time, post_q)
    ticks = itertools.count(102.5, .01)
    monkeypatch.setattr(execution, "_wall_time", lambda: next(ticks))

    class Stock:
        def __init__(self):
            self.calls = 0

        def follow_stock_force_insertion(
                self, path, *, baseline_force_robot_n, force_axis_robot,
                force_limit_action):
            self.calls += 1
            assert force_limit_action == "retreat"
            np.testing.assert_array_equal(path, axial)
            np.testing.assert_array_equal(
                baseline_force_robot_n, args["pre_state"].wrench[:3])
            np.testing.assert_array_equal(force_axis_robot, [0., 0., 1.])
            return {
                "schema": "precision_insertion_stock_force_result_v1",
                "started_at_s": 102.55, "completed_at_s": 102.65,
                "safety_abort": contact, "retreat_completed": contact,
                "force_limit_exceeded": contact,
                "force_limit_action": force_limit_action,
                "terminal_hold_acknowledged": True,
                "force_threshold_n": 12., "contact_wrench": None,
                "force_metric": (
                    "increment_from_preinsert_along_socket_axis"),
                "terminal_arm_q": post_q.tolist(),
                "speed_source": "stock_franka_traj_speed",
            }

        def stop_and_acknowledge(self):
            return {"acknowledged": True}

    stock = Stock()
    if first_party_residual:
        # The first-party follower has already accepted a stationary endpoint
        # within its stock 0.04 rad L2 tolerance.
        monkeypatch.setattr(execution, "FrankaForceStopInsertionAdapter", Stock)
        pre_q = args["pre_state"].full_q.copy()
        pre_q[4] += .023
        args["pre_state"] = replace(args["pre_state"], full_q=pre_q)
    args["adapter"] = stock
    args["contact_limits"] = None
    args["contact_commissioning_path"] = tmp_path / "absent_contact_review.json"
    args["watchdog_commissioning_path"] = tmp_path / "absent_review.json"
    record = execute_bound_guarded_insertion(
        **args, enable_robot_motion=True)
    assert stock.calls == 1
    assert record["safety_abort"] is contact
    metric = Path(record["metric_record"]["path"])
    assert json.loads(metric.read_text())["measurement"]["key_depth_interval_m"] is None
    force_quality = json.loads((args["runner"]._attempt_dir /
                                "insertion_force_quality.json").read_text())
    assert force_quality["force_limit_exceeded"] is contact
    assert force_quality["smooth_insertion"] is (not contact)
    assert force_quality["insertion_success"] is None
    handoff_path = args["handoff_report_path"]
    handoff_path.write_text(json.dumps({
        "schema": "precision_insertion_guarded_axial_handoff_v1"}),
        encoding="utf-8")
    # Replay the stock metric with the exact bound handoff schema. Rebind
    # the metric's digest because this fake fixture changes the report bytes.
    metric_row = json.loads(metric.read_text())
    metric_row["axial_handoff"]["sha256"] = _sha(handoff_path)
    metric.write_text(json.dumps(metric_row), encoding="utf-8")
    monkeypatch.setattr(insertion_checkpoint, "verify_guarded_axial_handoff",
                        lambda _: {**execution.verify_guarded_axial_handoff(
                            handoff_path), "decision_timestamp_s": 102.1})
    replayed, _, _ = insertion_checkpoint._metric_record(
        metric, attempt_id=args["runner"]._attempt.attempt_id,
        candidate_id=args["runner"]._attempt.candidate_id,
        session_calibration_sha256=args["runner"].session_sha256)
    assert replayed["measurement"]["safety_abort"] is contact
    if contact:
        withdrawal = Path(record["withdrawal_record_path"])
        assert json.loads(withdrawal.read_text())["source"] == (
            "stock_franka_force_stop_follow")
    else:
        assert record["withdrawal_record_path"] is None


def test_repeat_mode_records_force_limit_without_withdrawal(
        tmp_path, monkeypatch):
    args = _setup(tmp_path, monkeypatch)
    with np.load(tmp_path / "axial.npz", allow_pickle=False) as archive:
        axial = archive["axial"]
    contact_q = (axial[0, :7] + axial[-1, :7]) / 2.
    args["read_post_state"] = lambda: _state(102.64, contact_q)
    ticks = itertools.count(102.5, .01)
    monkeypatch.setattr(execution, "_wall_time", lambda: next(ticks))

    class Stock:
        calls = 0

        def follow_stock_force_insertion(
                self, path, *, baseline_force_robot_n, force_axis_robot,
                force_limit_action):
            self.calls += 1
            assert force_limit_action == "release_and_continue"
            return {
                "schema": "precision_insertion_stock_force_result_v1",
                "started_at_s": 102.55, "completed_at_s": 102.63,
                "safety_abort": True, "retreat_completed": False,
                "force_limit_exceeded": True,
                "force_limit_action": force_limit_action,
                "terminal_hold_acknowledged": True,
                "terminal_arm_q": contact_q.tolist(),
                "force_threshold_n": 12.,
                "force_metric": (
                    "increment_from_preinsert_along_socket_axis"),
                "contact_force_increment_axis_n": 12.4,
            }

        def stop_and_acknowledge(self):
            return {"acknowledged": True}

    args.update(
        adapter=Stock(), contact_limits=None,
        contact_commissioning_path=tmp_path / "absent_contact_review.json",
        watchdog_commissioning_path=tmp_path / "absent_review.json")
    record = execute_bound_guarded_insertion(
        **args, enable_robot_motion=True,
        force_limit_action="release_and_continue")
    assert record["safety_abort"] is True
    assert record["retreat_completed"] is False
    assert record["force_limit_exceeded"] is True
    assert record["force_limit_action"] == "release_and_continue"
    assert record["withdrawal_record_path"] is None
    quality = json.loads(Path(
        record["force_quality_record"]["path"]).read_text())
    assert quality["smooth_insertion"] is False
    assert quality["insertion_success"] is None


def test_guarded_insertion_stops_on_changed_metric(tmp_path, monkeypatch):
    args = _setup(tmp_path, monkeypatch)
    args["adapter"].bad_metric_hash = True
    with pytest.raises(RuntimeError, match="metric record changed"):
        execute_bound_guarded_insertion(
            **args, enable_robot_motion=True)
    assert args["adapter"].stops == 1
    failure = json.loads((args["runner"]._attempt_dir /
                          "guarded_insertion_failure.json").read_text())
    assert failure["robot_state_after_failure"] == (
        "unknown_requires_supervised_recovery")


def test_guarded_insertion_rejects_unreviewed_contact_limits(
    tmp_path, monkeypatch,
):
    args = _setup(tmp_path, monkeypatch)
    review = args["contact_commissioning_path"]
    content = json.loads(review.read_text(encoding="utf-8"))
    content["contact_limits"]["max_axial_force_n"] = 999.
    review.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match="matching contact review"):
        execute_bound_guarded_insertion(
            **args, enable_robot_motion=True)
    assert args["adapter"].calls == 0
    assert not (args["runner"]._attempt_dir /
                "guarded_insertion_started.json").exists()


def test_guarded_insertion_rejects_foreign_handoff_without_command(
    tmp_path, monkeypatch,
):
    args = _setup(tmp_path, monkeypatch)
    foreign = tmp_path / "other_attempt" / "report.json"
    foreign.parent.mkdir()
    foreign.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="outside this attempt"):
        execute_bound_guarded_insertion(
            **{**args, "handoff_report_path": foreign},
            enable_robot_motion=True)
    assert args["adapter"].calls == 0


def test_observed_xy_retry_reuses_guarded_controller_with_retry_handoff(
    tmp_path, monkeypatch,
):
    args = _setup(tmp_path, monkeypatch)
    runner = args["runner"]
    runner._attempt.labels["insertion_success"] = False
    runner._attempt._pending_retry = True
    plan = tmp_path / "retry_plan.json"
    plan.write_text(json.dumps({"choice_id": "x_plus_1mm"}), encoding="utf-8")
    runner._attempt.events = [{
        "stage": "xy_retry", "value": "x_plus_1mm",
        "evidence_refs": {"live_preflight": str(plan)},
    }]
    runner.verify_current_preflight_evidence = lambda: None
    monkeypatch.setattr(SessionRunner, "current_decision", lambda self:
                        SimpleNamespace(
                            action="await_retry_execution_and_observation"))
    retry_dir = (runner._attempt_dir /
                 "observed_retry_axial_handoffs" / "000")
    retry_dir.mkdir(parents=True)
    retry_report = retry_dir / "report.json"
    retry_report.write_text("{}", encoding="utf-8")
    with np.load(tmp_path / "axial.npz", allow_pickle=False) as archive:
        axial = archive["axial"]
    handoff = {
        "attempt_id": runner._attempt.attempt_id,
        "candidate_id": runner._attempt.candidate_id,
        "session_calibration_sha256": runner.session_sha256,
        "mode": {"family": "cylinder"},
        "xy_preflight_report_path": str(plan),
        "trajectory_archive_path": str(tmp_path / "axial.npz"),
        "trajectory_archive_sha256": _sha(tmp_path / "axial.npz"),
        "axial_sample_count": 2,
        "axial_start_q": axial[0].tolist(),
        "axial_end_q": axial[-1].tolist(),
        "decision_timestamp_s": 102.1,
        "measured_start": _state(102.0, np.full(7, .03)).to_record(),
    }
    monkeypatch.setattr(execution, "verify_observed_retry_axial_handoff",
                        lambda _path: handoff)
    metric = {
        "schema": "precision_insertion_guarded_execution_v2",
        "axial_handoff": {"path": str(retry_report),
                            "sha256": _sha(retry_report)},
        "measurement": {"safety_abort": False, "grasp_held": True},
    }
    monkeypatch.setattr(execution, "_metric_record", lambda *_a, **_k:
                        (metric, 102.33, 102.5))
    result = execute_bound_guarded_insertion(
        **{**args, "handoff_report_path": retry_report},
        enable_robot_motion=True, observed_xy_retry=True)
    assert result["safety_abort"] is False
    assert runner._attempt.labels["insertion_success"] is False
    assert (runner._attempt_dir /
            "observed_retry_guarded_insertion_execution.json").is_file()
