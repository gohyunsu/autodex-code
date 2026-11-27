"""Lift adapter records only measured controller samples, never a fake pass."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from precision_insertion import franka_measured_lift as measured  # noqa: E402


class _Arm:
    def __init__(self, force=1.):
        self.force = force
        self.uptime = 1.

    def get_data(self):
        self.uptime += .001
        return {"qpos": np.zeros(7), "qvel": np.zeros(7),
                "wrench": np.array([self.force, 0., 0., 0., 0., 0.]),
                "time": self.uptime}

    def is_error(self):
        return False

    def set_joint_velocity(self, velocity, *, duration_ms):
        self.last_command = np.asarray(velocity, dtype=float)
        self.last_duration_ms = duration_ms
        return {"type": "success"}


class _Hand:
    def __init__(self):
        self.action = np.full(6, 500.)
        self.measured = self.action.copy()

    def get_data(self):
        return {"action": self.action.copy(),
                "qpos": self.measured.copy(), "time": time.time()}


class _Executor:
    def __init__(self, force=1., *, sample_count=3):
        self.arm = _Arm(force)
        self.hand = _Hand()
        self._holding_object = True
        self.sample_count = sample_count
        self.stop_calls = 0

    def follow_joint_trajectory(self, path, raw_hold):
        assert path.shape == (3, 13)
        assert raw_hold.shape == (3, 6)
        for index in range(self.sample_count):
            self.arm.get_data()
            self.arm.set_joint_velocity(
                np.full(7, index + 1., dtype=float), duration_ms=50)

    def stop_and_acknowledge(self):
        self.stop_calls += 1
        return {"acknowledged": True}


def _adapter(tmp_path, monkeypatch, executor):
    monkeypatch.setattr(measured, "is_demo_completion_checked_executor",
                        lambda item: item is executor)
    binary = tmp_path / "franka_daemon"
    binary.write_bytes(b"test binary, never robot code")
    return measured.FrankaMeasuredLiftAdapter(
        executor=executor, daemon_binary_path=binary,
        trace_root=tmp_path / "traces",
        limits=measured.MeasuredLiftMonitorLimits(.1))


def _follow(adapter):
    return adapter.follow_lift(
        np.zeros((3, 13)), max_duration_s=1.,
        expected_hand_raw=np.full(6, 500.),
        trajectory_sha256="a" * 64)


def test_lift_adapter_records_actual_arm_and_hand_samples(tmp_path, monkeypatch):
    executor = _Executor()
    adapter = _adapter(tmp_path, monkeypatch, executor)
    result = _follow(adapter)
    assert result["trajectory_complete"] is True
    assert result["force_abort"] is False
    assert result["terminal_hold_acknowledged"] is True
    assert executor.stop_calls == 1
    assert executor.arm.__class__ is _Arm  # proxy restored
    trace = json.loads(Path(result["controller_trace_path"]).read_text())
    assert trace["status"] == "completed"
    assert len(trace["samples"]) == 3
    assert trace["samples"][0]["force_norm_n"] == 1.
    assert trace["samples"][0]["hand_raw_measured"] == [500.] * 6
    assert trace["samples"][0]["base_action"] is None
    assert trace["samples"][1]["base_action"] == {
        "kind": "joint_velocity", "values": [1.] * 7}


def test_one_missing_modbus_reply_does_not_abort_held_motion(tmp_path, monkeypatch):
    executor = _Executor(sample_count=4)
    original = executor.hand.get_data
    calls = 0

    def sometimes_missing():
        nonlocal calls
        calls += 1
        sample = original()
        if calls == 2:
            sample["qpos"] = None
        return sample

    executor.hand.get_data = sometimes_missing
    result = _follow(_adapter(tmp_path, monkeypatch, executor))
    trace = json.loads(Path(result["controller_trace_path"]).read_text())
    assert trace["status"] == "completed"
    assert len(trace["samples"]) == 3
    assert executor.stop_calls == 1


def test_object_blocks_hand_closure_without_aborting_lift(tmp_path, monkeypatch):
    executor = _Executor()
    executor.hand.action[:] = 600.
    executor.hand.measured[:] = 500.
    adapter = _adapter(tmp_path, monkeypatch, executor)
    result = _follow(adapter)
    trace = json.loads(Path(result["controller_trace_path"]).read_text())
    assert trace["status"] == "completed"
    assert trace["samples"][0]["hand_tracking_error_raw"] == 0.
    assert trace["samples"][0]["hand_raw_commanded"] == [600.] * 6


def test_previous_squeeze_command_can_settle_into_measured_hold(
        tmp_path, monkeypatch):
    class SettlingExecutor(_Executor):
        def follow_joint_trajectory(self, path, raw_hold):
            for _ in range(self.sample_count):
                self.arm.get_data()
                self.hand.action[:] = raw_hold[0]

    executor = SettlingExecutor()
    executor.hand.action[-1] = 600.
    adapter = _adapter(tmp_path, monkeypatch, executor)
    result = _follow(adapter)
    trace = json.loads(Path(result["controller_trace_path"]).read_text())
    assert trace["status"] == "completed"
    assert trace["samples"][0]["hand_raw_commanded"][-1] == 600.
    assert trace["samples"][1]["hand_raw_commanded"][-1] == 500.
    assert all(sample["hand_raw_measured"] == [500.] * 6
               for sample in trace["samples"])


def test_lift_wrench_is_recorded_without_an_extra_abort_threshold(
        tmp_path, monkeypatch):
    executor = _Executor(force=10.)
    adapter = _adapter(tmp_path, monkeypatch, executor)
    result = _follow(adapter)
    assert executor.stop_calls == 1
    trace = json.loads(Path(result["controller_trace_path"]).read_text())
    assert trace["status"] == "completed"
    assert trace["samples"][0]["force_norm_n"] == 10.


def test_lift_without_advancing_feedback_fails(tmp_path, monkeypatch):
    executor = _Executor(sample_count=0)
    adapter = _adapter(tmp_path, monkeypatch, executor)
    with pytest.raises(RuntimeError, match="measured FR3 lift aborted"):
        _follow(adapter)
    trace_path = next((tmp_path / "traces").glob("lift_*/controller_trace.json"))
    trace = json.loads(trace_path.read_text())
    assert trace["status"] == "aborted"
    assert trace["samples"] == []
    assert executor.stop_calls == 1


def test_lift_requires_prior_squeeze_and_checked_executor(tmp_path, monkeypatch):
    executor = _Executor()
    adapter = _adapter(tmp_path, monkeypatch, executor)
    executor._holding_object = False
    with pytest.raises(ValueError, match="active grasp"):
        _follow(adapter)
    assert not (tmp_path / "traces").exists()
    with pytest.raises(TypeError, match="checked FR3 executor"):
        measured.FrankaMeasuredLiftAdapter(
            executor=object(), daemon_binary_path=tmp_path / "daemon",
            trace_root=tmp_path / "other", limits=adapter.limits)


@pytest.mark.parametrize("stage", ["transfer", "lateral"])
def test_held_motion_writes_three_measured_source_records(
    tmp_path, monkeypatch, stage,
):
    executor = _Executor()
    adapter = _adapter(tmp_path, monkeypatch, executor)
    result = getattr(adapter, f"follow_{stage}")(
        np.zeros((3, 13)), max_duration_s=1.,
        expected_hand_raw=np.full(6, 500.),
        trajectory_sha256="a" * 64)
    assert result["schema"] == f"precision_insertion_external_{stage}_result_v1"
    assert result["trajectory_complete"] is True
    assert result["safety_abort"] is False
    assert result["grasp_held"] is True
    assert result["grasp_held_scope"].endswith("not_key_presence")
    assert result["terminal_hold_acknowledged"] is True
    assert executor.stop_calls == 1
    assert executor.arm.__class__ is _Arm
    assert set(result["source_records"]) == {
        "trajectory_feedback", "safety", "grasp_state"}
    paths = set()
    for name, source in result["source_records"].items():
        path = Path(source["path"])
        paths.add(path)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]
        record = json.loads(path.read_text())
        assert record["source"] == name
        assert len(record["samples"]) == 3
    assert len(paths) == 3
    assert json.loads(
        Path(result["source_records"]["trajectory_feedback"]["path"])
        .read_text())["samples"][0]["arm_q"] == [0.] * 7
    trajectory_feedback = json.loads(
        Path(result["source_records"]["trajectory_feedback"]["path"])
        .read_text())
    assert trajectory_feedback["samples"][0]["base_action"] is None
    assert trajectory_feedback["samples"][1]["base_action"] == {
        "kind": "joint_velocity", "values": [1.] * 7}
    assert json.loads(
        Path(result["source_records"]["safety"]["path"])
        .read_text())["samples"][0]["force_norm_n"] == 1.
    grasp = json.loads(
        Path(result["source_records"]["grasp_state"]["path"]).read_text())
    assert grasp["samples"][0]["hand_raw_measured"] == [500.] * 6
    assert grasp["grasp_held_scope"].endswith("not_key_presence")


def test_held_transfer_records_wrench_without_extra_abort(
    tmp_path, monkeypatch,
):
    executor = _Executor(force=10.)
    adapter = _adapter(tmp_path, monkeypatch, executor)
    result = adapter.follow_transfer(
        np.zeros((3, 13)), max_duration_s=1.,
        expected_hand_raw=np.full(6, 500.),
        trajectory_sha256="a" * 64)
    assert executor.stop_calls == 1
    trace = next((tmp_path / "traces").glob("transfer_*/controller_trace.json"))
    assert json.loads(trace.read_text())["status"] == "completed"
    safety = json.loads(Path(result["source_records"]["safety"]["path"]).read_text())
    assert safety["samples"][0]["force_norm_n"] == 10.


def test_held_motion_rejects_changing_hand_path(tmp_path, monkeypatch):
    adapter = _adapter(tmp_path, monkeypatch, _Executor())
    path = np.zeros((3, 13))
    path[-1, 7] = .1
    with pytest.raises(ValueError, match="finite held path"):
        adapter.follow_lateral(
            path, max_duration_s=1.,
            expected_hand_raw=np.full(6, 500.),
            trajectory_sha256="a" * 64)


def test_held_motion_rejects_unacknowledged_terminal_stop(
    tmp_path, monkeypatch,
):
    executor = _Executor()
    executor.stop_and_acknowledge = lambda: {"acknowledged": False}
    adapter = _adapter(tmp_path, monkeypatch, executor)
    with pytest.raises(RuntimeError, match="measured FR3 transfer aborted"):
        adapter.follow_transfer(
            np.zeros((3, 13)), max_duration_s=1.,
            expected_hand_raw=np.full(6, 500.),
            trajectory_sha256="a" * 64)
    trace = next((tmp_path / "traces").glob("transfer_*/controller_trace.json"))
    assert json.loads(trace.read_text())["status"] == "aborted"
    assert not list((tmp_path / "traces").glob("transfer_*/grasp_state.json"))
