"""Fake-adapter tests; never command a real Franka or certify a watchdog."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures(
    "mock_axis_for_fake_planner", "mock_curobo_compat_for_composition")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from precision_insertion import lift_execution, measured_lift_preflight  # noqa: E402
from precision_insertion.lift_execution import (  # noqa: E402
    LiftExecutionLimits, execute_bound_measured_lift,
)
from precision_insertion.config import select_mode  # noqa: E402
from precision_insertion.franka_measured_lift import FrankaMeasuredLiftAdapter  # noqa: E402
from test_measured_lift_preflight import _fixture, _state  # noqa: E402


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _Adapter:
    def __init__(self, tmp_path):
        self.daemon_binary_path = tmp_path / "reviewed_daemon"
        self.daemon_binary_path.write_bytes(b"fake-test-binary")
        self.trace = tmp_path / "controller_trace.json"
        self.trace.write_text(json.dumps({"test_only": True}))
        self.calls = 0
        self.stops = 0
        self.fail = False
        self.expected_hand_raw = 600.

    def follow_lift(self, path, *, max_duration_s, expected_hand_raw,
                    trajectory_sha256):
        self.calls += 1
        assert path.shape == (2, 13)
        assert np.allclose(path[:, 7:], path[0, 7:])
        assert np.all(expected_hand_raw == self.expected_hand_raw)
        assert max_duration_s == .5
        if self.fail:
            raise RuntimeError("simulated controller abort")
        return {
            "schema": "precision_insertion_external_lift_result_v1",
            "trajectory_complete": True, "force_abort": False,
            "terminal_hold_acknowledged": True,
            "trajectory_sha256": trajectory_sha256,
            "started_at_s": 102.23, "completed_at_s": 102.5,
            "controller_trace_path": str(self.trace),
            "controller_trace_sha256": _sha(self.trace),
        }

    def stop_and_acknowledge(self):
        self.stops += 1
        return {"acknowledged": True}


def _setup(tmp_path, monkeypatch, *, nominal_unbounded=False):
    args, _calls, _log, _marker = _fixture(tmp_path, monkeypatch)
    if nominal_unbounded:
        args["runner"].mode = select_mode("cylinder", 20)
        args["bounds"] = None
    chain = measured_lift_preflight.plan_measured_lift_chain(**args)
    runner = args["runner"]
    measured_lift_preflight.write_measured_lift_chain(
        chain, tmp_path / "measured_chain")
    report = tmp_path / "measured_chain" / "report.json"
    runner._measured_lift_preflight = chain
    runner._measured_lift_report_path = report
    runner._measured_lift_report_sha256 = _sha(report)
    adapter = _Adapter(tmp_path)
    commissioning = tmp_path / "watchdog_review.json"
    commissioning.write_text(json.dumps({
        "schema": "precision_insertion_robot_watchdog_commissioning_v1",
        "reviewed_by": "fake-test-reviewer", "tested_at_s": 102.,
        "daemon_binary_path": str(adapter.daemon_binary_path),
        "daemon_binary_sha256": _sha(adapter.daemon_binary_path),
        "command_expiry_s": .05,
        "stale_command_timeout_test_passed": True,
        "disconnect_stop_test_passed": True,
        "stop_ack_test_passed": True,
        "e_stop_test_passed": True,
    }))
    limits = LiftExecutionLimits(
        max_start_age_s=.5, max_end_state_age_s=.5,
        max_start_joint_error_rad=.01, max_end_joint_error_rad=.01,
        max_hand_drift_raw=5., max_arm_hand_skew_s=.01,
        max_hand_command_error_raw=10., max_arm_velocity_rad_s=.01,
        max_execution_duration_s=.5, max_watchdog_command_age_s=.1,
        max_commissioning_record_age_s=1.)
    clock = iter([102.2, 102.22, 102.7])
    monkeypatch.setattr(lift_execution, "_wall_time", lambda: next(clock))
    kwargs = dict(
        runner=runner, adapter=adapter, pre_state=args["joint_sample"],
        read_post_state=lambda: _state(
            102.55, np.array([.13, .03, .03, .03, .03, .03, .03])),
        limits=limits, commissioning_record_path=commissioning,
        motion_interlock=lambda: True)
    return kwargs


def test_measured_lift_requires_explicit_motion_opt_in(tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch)
    with pytest.raises(PermissionError, match="interlock"):
        execute_bound_measured_lift(**kwargs)
    assert kwargs["adapter"].calls == 0
    assert not (kwargs["runner"]._attempt_dir / "lift_started.json").exists()


def test_bound_lift_writes_observation_eligible_log_not_grasp_label(
        tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch)
    result = execute_bound_measured_lift(
        **kwargs, enable_robot_motion=True)
    assert result["trajectory_complete"] is True
    assert result["force_abort"] is False
    assert result["post_state"]["full_q"][0] == pytest.approx(.13)
    assert "grasp_success" not in result
    assert kwargs["adapter"].calls == 1
    assert (kwargs["runner"]._attempt_dir / "lift_execution.json").is_file()
    with pytest.raises(FileExistsError, match="already started"):
        execute_bound_measured_lift(**kwargs, enable_robot_motion=True)


def test_explicit_cylinder_nominal_chain_can_reach_lift_adapter(
        tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch, nominal_unbounded=True)
    assert kwargs["runner"]._measured_lift_preflight.status == (
        "measured_nominal_lift_pass")
    result = execute_bound_measured_lift(
        **kwargs, enable_robot_motion=True)
    assert result["trajectory_complete"] is True
    assert kwargs["adapter"].calls == 1


def test_hand_can_settle_after_squeeze_before_lift(tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch, nominal_unbounded=True)
    start = kwargs["pre_state"]
    kwargs["pre_state"] = _state(
        start.sample_timestamp_s, start.full_q[:7], raw=680.)
    kwargs["adapter"].expected_hand_raw = 680.
    result = execute_bound_measured_lift(
        **kwargs, enable_robot_motion=True)
    assert result["trajectory_complete"] is True
    assert kwargs["adapter"].calls == 1


def test_fresh_equivalent_start_does_not_require_midpoint_timestamp_order(
        tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch, nominal_unbounded=True)
    measured = kwargs["runner"]._measured_lift_preflight.measured_start
    kwargs["pre_state"] = _state(
        measured.sample_timestamp_s - .01, measured.full_q[:7])
    result = execute_bound_measured_lift(
        **kwargs, enable_robot_motion=True)
    assert result["trajectory_complete"] is True
    assert kwargs["adapter"].calls == 1


def test_stale_equivalent_start_is_rejected_by_configured_age(
        tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch, nominal_unbounded=True)
    measured = kwargs["runner"]._measured_lift_preflight.measured_start
    kwargs["pre_state"] = _state(101.69, measured.full_q[:7])
    with pytest.raises(ValueError, match="sample_age_s=0.510000"):
        execute_bound_measured_lift(**kwargs, enable_robot_motion=True)
    assert kwargs["adapter"].calls == 0


def test_live_refresh_occurs_after_lift_evidence_loading(
        tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch, nominal_unbounded=True)
    measured = kwargs["runner"]._measured_lift_preflight.measured_start
    kwargs["pre_state"] = _state(99., measured.full_q[:7])
    kwargs["read_pre_state"] = lambda: _state(102., measured.full_q[:7])
    result = execute_bound_measured_lift(
        **kwargs, enable_robot_motion=True)
    assert result["pre_state"]["sample_timestamp_s"] == 102.
    assert kwargs["adapter"].calls == 1


def test_live_refresh_still_rejects_real_lift_start_mismatch(
        tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch, nominal_unbounded=True)
    measured = kwargs["runner"]._measured_lift_preflight.measured_start
    kwargs["read_pre_state"] = lambda: _state(
        102., measured.full_q[:7] + .02)
    with pytest.raises(ValueError, match="joint_error_rad=0.020000"):
        execute_bound_measured_lift(**kwargs, enable_robot_motion=True)
    assert kwargs["adapter"].calls == 0


def test_small_distributed_clock_lead_is_accepted_before_lift(
        tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch, nominal_unbounded=True)
    measured = kwargs["runner"]._measured_lift_preflight.measured_start
    kwargs["pre_state"] = _state(102.203, measured.full_q[:7])
    result = execute_bound_measured_lift(
        **kwargs, enable_robot_motion=True)
    assert result["trajectory_complete"] is True
    assert kwargs["adapter"].calls == 1


def test_lift_keeps_stock_squeeze_command_when_object_blocks_finger(
        tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch, nominal_unbounded=True)
    start = kwargs["pre_state"]
    commanded = start.hand_raw_commanded.copy()
    commanded[-1] += 80.
    kwargs["pre_state"] = replace(
        start, hand_raw_commanded=commanded,
        max_hand_command_error_raw=80.)
    kwargs["adapter"].expected_hand_raw = commanded
    result = execute_bound_measured_lift(
        **kwargs, enable_robot_motion=True)
    assert result["trajectory_complete"] is True


def test_first_party_stock_identity_is_saved_without_review_record(
        tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch, nominal_unbounded=True)
    fake = kwargs["adapter"]
    adapter = object.__new__(FrankaMeasuredLiftAdapter)
    monkeypatch.setattr(
        FrankaMeasuredLiftAdapter, "follow_lift",
        lambda self, *args, **named: fake.follow_lift(*args, **named))
    monkeypatch.setattr(
        FrankaMeasuredLiftAdapter, "stop_and_acknowledge",
        lambda self: fake.stop_and_acknowledge())
    monkeypatch.setattr(
        lift_execution, "verify_stock_daemon_identity",
        lambda **_named: {
            "schema": "precision_insertion_stock_daemon_identity_v1",
            "physical_watchdog_tested": False,
        })
    kwargs["adapter"] = adapter
    kwargs["commissioning_record_path"] = None
    result = execute_bound_measured_lift(**kwargs, enable_robot_motion=True)
    assert result["commissioning"]["schema"] == (
        "precision_insertion_stock_daemon_identity_v1")
    assert result["commissioning"]["physical_watchdog_tested"] is False
    assert fake.calls == 1


def test_lift_adapter_error_latches_failure_and_supervised_recovery(
        tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch)
    kwargs["adapter"].fail = True
    with pytest.raises(RuntimeError, match="simulated controller abort"):
        execute_bound_measured_lift(**kwargs, enable_robot_motion=True)
    assert kwargs["adapter"].stops == 1
    failure = json.loads((kwargs["runner"]._attempt_dir /
                          "lift_failure.json").read_text())
    assert failure["robot_state_after_failure"] == (
        "unknown_requires_supervised_recovery")
    assert not (kwargs["runner"]._attempt_dir / "lift_execution.json").exists()


def test_lift_refuses_unreviewed_or_changed_daemon_binary(
        tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch)
    kwargs["adapter"].daemon_binary_path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="no matching reviewed watchdog"):
        execute_bound_measured_lift(**kwargs, enable_robot_motion=True)
    assert kwargs["adapter"].calls == 0


def test_lift_accepts_fresh_endpoint_after_slow_trace_write(
        tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch)
    kwargs["read_post_state"] = lambda: _state(
        115.65, np.array([.13, .03, .03, .03, .03, .03, .03]))
    clock = iter([102.2, 102.22, 115.7])
    monkeypatch.setattr(lift_execution, "_wall_time", lambda: next(clock))
    result = execute_bound_measured_lift(**kwargs, enable_robot_motion=True)
    assert result["post_state"]["sample_timestamp_s"] == 115.65
    assert kwargs["adapter"].stops == 0


def test_lift_accepts_endpoint_sampled_just_before_completion(
        tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch)
    kwargs["read_post_state"] = lambda: _state(
        102.49, np.array([.13, .03, .03, .03, .03, .03, .03]))
    result = execute_bound_measured_lift(**kwargs, enable_robot_motion=True)
    assert result["post_state"]["sample_timestamp_s"] == 102.49


def test_lift_accepts_small_distributed_clock_lead_at_endpoint(
        tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch)
    kwargs["read_post_state"] = lambda: _state(
        102.703, np.array([.13, .03, .03, .03, .03, .03, .03]))
    result = execute_bound_measured_lift(**kwargs, enable_robot_motion=True)
    assert result["post_state"]["sample_timestamp_s"] == 102.703
