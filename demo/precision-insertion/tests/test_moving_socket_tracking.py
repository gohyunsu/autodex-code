"""Offline contracts for native multi-object moving-socket tracking."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from precision_insertion import moving_socket_runtime as runtime_module  # noqa: E402
from precision_insertion.moving_socket_runtime import (  # noqa: E402
    MovingSocketMVGoTrackRuntime,
)
from precision_insertion.moving_socket_descent import (  # noqa: E402
    MovingSocketDescentController, MovingSocketDescentPlan,
)
from precision_insertion.mvgotrack import (  # noqa: E402
    MVGoTrackPose, TRACKED_POSE_SCHEMA_MULTI,
    average_axisymmetric_socket_poses,
    canonicalize_axisymmetric_socket_pose,
    socket_motion_exceeds_alignment,
)


def _pose_message(*, name: str, object_id: int, frame_seq: int) -> dict:
    return {
        "schema": TRACKED_POSE_SCHEMA_MULTI,
        "seq": frame_seq * 2 + object_id,
        "frame_seq": frame_seq,
        "object_id": object_id,
        "object": name,
        "frame": "world",
        "T": np.eye(4).tolist(),
        "valid": True,
        "status": "ok",
        "score": None,
        "frame_ids": {"cam0": 1, "cam1": 2, "cam2": 3, "cam3": 4},
        "stamp_capture": 1.0,
        "stamp_publish": 1.1,
        "calib_session": "calibration",
    }


def test_multi_object_pose_preserves_shared_frame_identity():
    key = MVGoTrackPose.from_message(
        _pose_message(name="key", object_id=1, frame_seq=17))
    socket = MVGoTrackPose.from_message(
        _pose_message(name="socket", object_id=2, frame_seq=17))

    assert key.schema == TRACKED_POSE_SCHEMA_MULTI
    assert key.frame_seq == socket.frame_seq == 17
    assert key.object_id == 1 and socket.object_id == 2
    assert key.to_record()["frame_seq"] == 17


def test_multi_object_pose_rejects_missing_shared_frame_identity():
    message = _pose_message(name="key", object_id=1, frame_seq=17)
    del message["frame_seq"]
    with pytest.raises(ValueError, match="identity"):
        MVGoTrackPose.from_message(message)


def test_capture4_manager_reuses_matching_multi_object_geometry(
        tmp_path, monkeypatch):
    manager_path = Path(__file__).resolve().parents[1] / (
        "capture4/manage_mvgotrack.py")
    spec = importlib.util.spec_from_file_location(
        "moving_socket_capture4_manager", manager_path)
    manager = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(manager)
    root = tmp_path / "capture4"
    (root / "cam_param").mkdir(parents=True)
    values = {camera: [camera] for camera in manager.CAMERAS}
    (root / "cam_param/intrinsics.json").write_text(json.dumps(values))
    (root / "cam_param/extrinsics.json").write_text(json.dumps(values))
    monkeypatch.setattr(manager, "ROOT", root)
    monkeypatch.setattr(manager, "SOURCE", root / "MV-GoTrack")
    monkeypatch.setattr(manager, "STATE", root / "state")
    objects = []
    for name in ("key", "socket"):
        mesh = tmp_path / f"{name}.obj"
        pose = tmp_path / f"T_world_{name}.txt"
        mesh.write_text(f"{name} mesh")
        np.savetxt(pose, np.eye(4))
        objects.append({
            "name": name, "mesh": str(mesh), "init_pose": str(pose)})
    objects_path = tmp_path / "objects.json"
    objects_path.write_text(json.dumps({"objects": objects}))
    args = SimpleNamespace(
        endpoint="tcp://147.46.219.136:5591",
        objects=objects_path, session=tmp_path / "session")
    parsed = manager._multi_specs(objects_path)
    active = {"mode": "multi", "objects": parsed}
    calls = []
    monkeypatch.setattr(manager, "_ensure_stream", lambda: None)
    monkeypatch.setattr(manager, "_pid", lambda name: 123)
    monkeypatch.setattr(manager, "_active_tracker", lambda: active)
    monkeypatch.setattr(
        manager, "_reinitialize_multi",
        lambda rows: calls.append([row["name"] for row in rows]))
    monkeypatch.setattr(
        manager, "_stop",
        lambda _name: pytest.fail("matching tracker was stopped"))
    monkeypatch.setattr(
        manager, "_spawn",
        lambda *_args: pytest.fail("matching tracker was restarted"))
    active_writes = []
    monkeypatch.setattr(
        manager, "_write_active_multi", lambda *row: active_writes.append(row))

    manager.start_multi(args)

    assert calls == [["key", "socket"]]
    assert active_writes == [(args, parsed)]
    command = manager._multi_tracker_command(args)
    assert command[command.index("--objects") + 1] == str(objects_path)
    assert command[command.index("--engine") + 1] == "off"
    for option in ("--min-score", "--max-workspace-m", "--max-jump-m"):
        assert command[command.index(option) + 1] == "0"


def test_initial_pair_defers_relative_alignment_until_planning(monkeypatch):
    runtime = object.__new__(MovingSocketMVGoTrackRuntime)
    runtime.config = SimpleNamespace(expected_calibration_session=None)
    runtime.runner = SimpleNamespace(
        mode=object(), shared_root=Path("/unused"),
        calibration=SimpleNamespace(record={"c2r": np.eye(4)}),
        _postlift_preflight=None)
    runtime._last_frame_seq = -1
    runtime._last_seq = -1
    key = MVGoTrackPose.from_message(
        _pose_message(name="key", object_id=1, frame_seq=4))
    socket = MVGoTrackPose.from_message(
        _pose_message(name="socket", object_id=2, frame_seq=4))
    pair = SimpleNamespace(frame_seq=4, key=key, socket=socket)
    monkeypatch.setattr(
        runtime_module, "validated_frozen_socket_pose",
        lambda **_kwargs: np.eye(4))
    monkeypatch.setattr(
        runtime_module, "canonicalize_axisymmetric_socket_pose",
        lambda **_kwargs: np.eye(4))
    alignment_calls = []
    monkeypatch.setattr(
        runtime_module, "alignment_from_tracker_pair",
        lambda **kwargs: alignment_calls.append(kwargs) or {
            "T_robot_socket": np.eye(4).tolist(), "frame_seq": 4})

    initial = runtime._accept_pair(pair)

    assert initial["status"] == "multi_object_tracker_initialized"
    assert alignment_calls == []
    assert not hasattr(runtime.runner, "_online_alignment")

    runtime.runner._postlift_preflight = SimpleNamespace(
        relation=SimpleNamespace(T_key_hand=np.eye(4)))
    runtime.planner = SimpleNamespace(fk_wrist=lambda _q: np.eye(4))
    runtime.read_state = lambda: SimpleNamespace(
        full_q=np.zeros(8), sample_timestamp_s=2.0)
    aligned = runtime._accept_pair(pair)

    assert len(alignment_calls) == 1
    np.testing.assert_allclose(alignment_calls[0]["key_pose_robot"], np.eye(4))
    assert aligned["frame_seq"] == 4
    assert runtime.runner._online_alignment == aligned


def test_held_key_control_pose_uses_wrist_fk_and_selected_relation():
    runtime = object.__new__(MovingSocketMVGoTrackRuntime)
    wrist = np.eye(4)
    wrist[:3, 3] = [.4, -.2, .7]
    key_hand = np.eye(4)
    key_hand[2, 3] = .08
    runtime.runner = SimpleNamespace(
        _postlift_preflight=SimpleNamespace(
            relation=SimpleNamespace(T_key_hand=key_hand)))
    runtime.planner = SimpleNamespace(fk_wrist=lambda _q: wrist)
    runtime.read_state = lambda: SimpleNamespace(
        full_q=np.zeros(8), sample_timestamp_s=3.0)

    key, record = runtime._held_key_pose_from_wrist()

    np.testing.assert_allclose(key, wrist @ np.linalg.inv(key_hand))
    assert record["source"] == (
        "measured_wrist_fk_plus_selected_grasp_relation")
    np.testing.assert_allclose(record["T_robot_key"], key)


def test_cinf_socket_reduction_ignores_axial_yaw_and_axis_sign():
    nominal = np.eye(4)
    nominal[:3, 3] = [.5, -.1, .2]
    yaw = np.eye(4)
    yaw[:3, :3] = np.asarray([
        [0., -1., 0.],
        [1., 0., 0.],
        [0., 0., 1.],
    ])
    yaw[:3, 3] = nominal[:3, 3]
    flipped = np.eye(4)
    flipped[:3, :3] = np.diag([1., -1., -1.])
    flipped[:3, 3] = nominal[:3, 3]

    reduced_yaw = canonicalize_axisymmetric_socket_pose(
        tracked_pose_world=yaw, T_world_robot=np.eye(4),
        nominal_socket_robot=nominal)
    reduced_flip = canonicalize_axisymmetric_socket_pose(
        tracked_pose_world=flipped, T_world_robot=np.eye(4),
        nominal_socket_robot=nominal)

    np.testing.assert_allclose(reduced_yaw, nominal, atol=1e-12)
    np.testing.assert_allclose(reduced_flip, nominal, atol=1e-12)


def test_cinf_temporal_average_suppresses_one_frame_axis_spike():
    nominal = np.eye(4)
    samples = []
    for angle_deg in (0., 1.5, 0.):
        angle = np.deg2rad(angle_deg)
        pose = np.eye(4)
        pose[:3, :3] = np.asarray([
            [np.cos(angle), 0., np.sin(angle)],
            [0., 1., 0.],
            [-np.sin(angle), 0., np.cos(angle)],
        ])
        pose[0, 3] = angle_deg * .001
        samples.append(pose)

    averaged = average_axisymmetric_socket_poses(
        samples, nominal_socket_robot=nominal)
    axis_angle = np.arccos(np.clip(averaged[2, 2], -1., 1.))

    assert np.rad2deg(axis_angle) == pytest.approx(.5, abs=.001)
    assert averaged[0, 3] == pytest.approx(.0005)


def test_cinf_temporal_average_ignores_axial_yaw_and_axis_sign():
    nominal = np.eye(4)
    yaw = np.eye(4)
    yaw[:3, :3] = np.asarray([
        [0., -1., 0.], [1., 0., 0.], [0., 0., 1.],
    ])
    flipped = np.eye(4)
    flipped[:3, :3] = np.diag([1., -1., -1.])

    averaged = average_axisymmetric_socket_poses(
        [nominal, yaw, flipped], nominal_socket_robot=nominal)

    np.testing.assert_allclose(averaged, nominal, atol=1e-12)


def test_socket_motion_reuses_alignment_tolerances_and_ignores_yaw():
    reference = np.eye(4)
    yaw = np.eye(4)
    yaw[:3, :3] = np.asarray([
        [0., -1., 0.],
        [1., 0., 0.],
        [0., 0., 1.],
    ])
    moved, record = socket_motion_exceeds_alignment(
        reference, yaw, translation_tolerance_m=.001,
        axis_tolerance_rad=np.deg2rad(1.))
    assert moved is False
    assert record["axis_change_rad"] == pytest.approx(0.)

    translated = np.eye(4)
    translated[0, 3] = .0011
    moved, record = socket_motion_exceeds_alignment(
        reference, translated, translation_tolerance_m=.001,
        axis_tolerance_rad=np.deg2rad(1.))
    assert moved is True
    assert record["requires_recorrection"] is True


def _plan(*, x: float, source: str) -> MovingSocketDescentPlan:
    axial = np.zeros((5, 7))
    axial[:, 0] = np.linspace(0., .04, len(axial))
    socket = np.eye(4)
    socket[0, 3] = x
    return MovingSocketDescentPlan(
        axial=axial, socket_pose_robot=socket,
        waypoint_count=2, source=source)


class _Adapter:
    def __init__(self):
        self.segments = []
        self.retreats = []
        self.clock = 0.

    def follow_stock_force_segment(
        self, axial, *, baseline_force_robot_n, force_axis_robot,
    ):
        self.segments.append(np.asarray(axial).copy())
        self.clock += 1.
        return {
            "schema": "precision_insertion_stock_force_result_v1",
            "started_at_s": self.clock - .5,
            "completed_at_s": self.clock,
            "safety_abort": False,
            "force_limit_exceeded": False,
            "retreat_completed": False,
            "force_limit_action": "release_and_continue",
            "contact_handling": "stroke_completed_without_force_limit",
            "terminal_arm_q": np.asarray(axial)[-1, :7].tolist(),
            "force_threshold_n": 10.,
            "force_metric": "increment_from_preinsert_along_socket_axis",
            "terminal_hold_acknowledged": True,
        }

    def retreat_stock_force_path(self, visited):
        self.retreats.append(np.asarray(visited).copy())
        return {"retreated": True}


class _ForceOnceAdapter(_Adapter):
    def follow_stock_force_segment(
        self, axial, *, baseline_force_robot_n, force_axis_robot,
    ):
        result = super().follow_stock_force_segment(
            axial, baseline_force_robot_n=baseline_force_robot_n,
            force_axis_robot=force_axis_robot)
        if len(self.segments) == 1:
            result.update({
                "safety_abort": True,
                "force_limit_exceeded": True,
                "force_limit_action": "retreat",
                "contact_handling": "held_at_contact",
                "contact_force_increment_axis_n": 12.4,
                "terminal_arm_q": np.asarray(axial)[-1, :7].tolist(),
            })
        return result


def test_stable_socket_completes_segmented_descent_without_replan():
    adapter = _Adapter()
    controller = MovingSocketDescentController(
        initial_plan=_plan(x=0., source="initial"),
        observe_socket=lambda: np.eye(4),
        recorrect_and_replan=lambda: pytest.fail("unexpected replan"),
        baseline_force=lambda: np.zeros(3),
        translation_tolerance_m=.001,
        axis_tolerance_rad=np.deg2rad(1.))

    result = controller.run(
        adapter, force_limit_action="release_and_continue")

    assert result["moving_socket_cycle_count"] == 1
    assert result["moving_socket_final_handoff_path"] == "initial"
    assert len(adapter.segments) == 2
    assert adapter.retreats == []


def test_force_stop_retreats_recorrects_and_retries_insertion():
    adapter = _ForceOnceAdapter()
    replans = []

    def replan():
        replans.append(True)
        return _plan(x=0., source="force_replanned")

    controller = MovingSocketDescentController(
        initial_plan=_plan(x=0., source="initial"),
        observe_socket=lambda: np.eye(4),
        recorrect_and_replan=replan,
        baseline_force=lambda: np.zeros(3),
        translation_tolerance_m=.001,
        axis_tolerance_rad=np.deg2rad(1.))

    result = controller.run(adapter, force_limit_action="retreat")

    assert replans == [True]
    assert len(adapter.retreats) == 1
    np.testing.assert_allclose(adapter.retreats[0], adapter.segments[0])
    assert len(adapter.segments) == 3
    assert result["safety_abort"] is False
    assert result["force_limit_exceeded"] is False
    assert result["moving_socket_force_limit_encountered"] is True
    assert result["moving_socket_force_retry_count"] == 1
    assert result["moving_socket_cycle_count"] == 2
    assert result["moving_socket_final_handoff_path"] == "force_replanned"
    force_event = result["moving_socket_cycles"][0]
    assert force_event["action"] == (
        "retreat_recorrect_replan_after_force")
    assert force_event["contact_force_increment_axis_n"] == 12.4


def test_release_policy_keeps_force_stop_terminal_without_recorrection():
    adapter = _ForceOnceAdapter()
    controller = MovingSocketDescentController(
        initial_plan=_plan(x=0., source="initial"),
        observe_socket=lambda: pytest.fail("unexpected socket observation"),
        recorrect_and_replan=lambda: pytest.fail("unexpected replan"),
        baseline_force=lambda: np.zeros(3),
        translation_tolerance_m=.001,
        axis_tolerance_rad=np.deg2rad(1.))

    result = controller.run(
        adapter, force_limit_action="release_and_continue")

    assert adapter.retreats == []
    assert result["safety_abort"] is True
    assert result["force_limit_exceeded"] is True
    assert result["moving_socket_force_limit_encountered"] is True
    assert result["moving_socket_force_retry_count"] == 0
    assert result["moving_socket_cycles"][0]["action"] == (
        "hold_for_release_after_force")


def test_socket_motion_retreats_visited_path_then_uses_replanned_descent():
    adapter = _Adapter()
    moved = np.eye(4)
    moved[0, 3] = .002
    updated = np.eye(4)
    updated[0, 3] = .002
    observations = iter([moved, moved, updated, updated])
    replans = []

    def replan():
        replans.append(True)
        return _plan(x=.002, source="replanned")

    controller = MovingSocketDescentController(
        initial_plan=_plan(x=0., source="initial"),
        observe_socket=lambda: next(observations),
        recorrect_and_replan=replan,
        baseline_force=lambda: np.zeros(3),
        translation_tolerance_m=.001,
        axis_tolerance_rad=np.deg2rad(1.))

    result = controller.run(
        adapter, force_limit_action="release_and_continue")

    assert replans == [True]
    assert len(adapter.retreats) == 1
    np.testing.assert_allclose(
        adapter.retreats[0], adapter.segments[0])
    assert len(adapter.segments) == 3
    assert result["moving_socket_final_handoff_path"] == "replanned"


def test_transient_socket_motion_is_confirmed_before_retreat():
    adapter = _Adapter()
    moved = np.eye(4)
    moved[0, 3] = .002
    observations = iter([moved, np.eye(4), np.eye(4)])
    controller = MovingSocketDescentController(
        initial_plan=_plan(x=0., source="initial"),
        observe_socket=lambda: next(observations),
        recorrect_and_replan=lambda: pytest.fail("unexpected replan"),
        baseline_force=lambda: np.zeros(3),
        translation_tolerance_m=.001,
        axis_tolerance_rad=np.deg2rad(1.))

    result = controller.run(
        adapter, force_limit_action="release_and_continue")

    assert adapter.retreats == []
    assert result["moving_socket_cycles"][0]["confirmed_moved"] is False
    assert result["moving_socket_cycles"][0]["action"] == (
        "ignore_transient_tracker_motion")
