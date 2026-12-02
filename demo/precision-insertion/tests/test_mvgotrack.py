from pathlib import Path
import importlib.util
import json
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from precision_insertion.mvgotrack import (  # noqa: E402
    MVGoTrackPose, symmetry_reduced_alignment,
)
from precision_insertion import same_trial_xy  # noqa: E402
from precision_insertion import mvgotrack_runtime  # noqa: E402
from precision_insertion.mvgotrack_runtime import (  # noqa: E402
    lift_retention_from_motion,
)
from precision_insertion.retry_session import (  # noqa: E402
    _saved_mvgotrack_next_trial_alignment,
)
from precision_insertion.live_key_trial import (  # noqa: E402
    ObservedLiveKey, PreparedLiveKeyTrial,
)


def _assets(root: Path):
    info = root / "key" / "processed_data" / "info"
    info.mkdir(parents=True)
    (info / "symmetry.json").write_text(json.dumps({
        "type": "Dinf", "center": [0., 0., .04],
        "axes": [{"axis": [0., 0., 1.], "fold": "inf"},
                 {"axis": [1., 0., 0.], "fold": 2}],
    }))


def _alignment(root: Path, tracked: np.ndarray):
    nominal = np.eye(4)
    nominal[:3, :3] = np.diag([1., -1., -1.])
    nominal[:3, 3] = [.003, -.004, .1]
    preinsert = nominal.copy()
    preinsert[:2, 3] = 0.
    return symmetry_reduced_alignment(
        tracked_pose_world=tracked, T_world_robot=np.eye(4),
        T_robot_socket=np.eye(4), T_robot_key_nominal=nominal,
        object_root=root, key_object="key",
        task_geometry={
            "key_frame": {
                "tip_z_m": .08, "insertion_axis": [0., 0., 1.]},
            "T_socket_key_preinsert": preinsert.tolist(),
        })


def test_dinf_reduction_discards_axial_yaw(tmp_path):
    _assets(tmp_path)
    tracked = np.eye(4)
    tracked[:3, :3] = np.diag([1., -1., -1.])
    tracked[:3, 3] = [.003, -.004, .1]
    yaw = np.array([[0., -1., 0., 0.], [1., 0., 0., 0.],
                    [0., 0., 1., 0.], [0., 0., 0., 1.]])
    first = _alignment(tmp_path, tracked)
    second = _alignment(tmp_path, tracked @ yaw)
    np.testing.assert_allclose(first["tip_socket_m"], [.003, -.004, .02])
    np.testing.assert_allclose(first["xy_correction_socket_m"], [-.003, .004])
    np.testing.assert_allclose(first["target_tip_socket_m"], [0., 0., .02])
    np.testing.assert_allclose(
        first["translation_correction_socket_m"], [-.003, .004, 0.])
    np.testing.assert_allclose(second["tip_socket_m"], first["tip_socket_m"])
    np.testing.assert_allclose(
        second["insertion_axis_socket"], first["insertion_axis_socket"])
    assert first["symmetry_reduction"]["axial_yaw_used"] is False


def test_dinf_end_exchange_preserves_physical_tip(tmp_path):
    _assets(tmp_path)
    first_pose = np.eye(4)
    first_pose[:3, :3] = np.diag([1., -1., -1.])
    first_pose[:3, 3] = [.003, -.004, .1]
    flip = np.eye(4)
    flip[:3, :3] = np.diag([1., -1., -1.])
    center = first_pose[:3, :3] @ np.array([0., 0., .04]) + first_pose[:3, 3]
    exchanged = first_pose @ flip
    exchanged[:3, 3] = center - exchanged[:3, :3] @ np.array([0., 0., .04])
    first = _alignment(tmp_path, first_pose)
    second = _alignment(tmp_path, exchanged)
    np.testing.assert_allclose(second["tip_socket_m"], first["tip_socket_m"])
    np.testing.assert_allclose(
        second["insertion_axis_socket"], first["insertion_axis_socket"])
    assert second["symmetry_reduction"]["end_exchange_applied"] is True


def test_tracker_world_pose_uses_saved_world_from_robot_direction(tmp_path):
    """C2R is T_world_robot, matching key/socket perception conversion."""
    _assets(tmp_path)
    angle = np.deg2rad(90.0)
    world_robot = np.eye(4)
    world_robot[:3, :3] = np.asarray([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    world_robot[:3, 3] = [1.0, -0.4, 0.2]
    robot_key = np.eye(4)
    robot_key[:3, 3] = [0.10, 0.20, 0.30]
    robot_socket = np.eye(4)
    robot_socket[:3, 3] = [0.05, 0.10, 0.25]

    result = symmetry_reduced_alignment(
        tracked_pose_world=world_robot @ robot_key,
        T_world_robot=world_robot,
        T_robot_socket=robot_socket,
        T_robot_key_nominal=robot_key,
        object_root=tmp_path, key_object="key",
        task_geometry={
            "key_frame": {
                "tip_z_m": .08, "insertion_axis": [0., 0., 1.]},
            "T_socket_key_preinsert": [
                [1., 0., 0., 0.], [0., 1., 0., 0.],
                [0., 0., 1., .05], [0., 0., 0., 1.]],
        })

    # Robot-frame tip [0.10, 0.20, 0.38] expressed in the socket frame.
    np.testing.assert_allclose(result["tip_socket_m"], [.05, .10, .13])
    np.testing.assert_allclose(
        result["xy_correction_socket_m"], [-.05, -.10])
    np.testing.assert_allclose(
        result["translation_correction_socket_m"], [-.05, -.10, 0.],
        atol=1e-12)
    np.testing.assert_allclose(result["target_tip_socket_m"], [0., 0., .13])
    np.testing.assert_allclose(result["insertion_axis_socket"], [0., 0., 1.])


def test_tracker_message_uses_native_valid_without_score_gate():
    row = MVGoTrackPose.from_message({
        "schema": "forgehand.tracked_pose.v1", "seq": 4,
        "object": "key", "frame": "world", "T": np.eye(4).tolist(),
        "valid": True, "status": "ok", "score": -100.,
        "frame_ids": {"a": 1, "b": 2, "c": 3, "d": 4},
        "stamp_capture": 1., "stamp_publish": 2.,
    })
    assert row.valid and row.score == -100.


def test_lift_retention_distinguishes_key_motion_from_contact_only():
    hand_start = np.eye(4)
    hand_after = np.eye(4)
    hand_after[2, 3] = .1
    key_start = np.eye(4)
    key_held = np.eye(4)
    key_held[1, 3] = .098
    key_missed = np.eye(4)
    key_missed[0, 3] = .0066

    held = lift_retention_from_motion(
        key_start_world=key_start, key_after_world=key_held,
        hand_start_robot=hand_start, hand_after_robot=hand_after)
    missed = lift_retention_from_motion(
        key_start_world=key_start, key_after_world=key_missed,
        hand_start_robot=hand_start, hand_after_robot=hand_after)

    assert held["grasp_success"] is True
    assert held["reason"] == "tracked_key_accompanied_measured_lift"
    assert missed["grasp_success"] is False
    assert missed["reason"] == "robotiq_contact_without_tracked_key_lift"


def test_capture4_manager_disables_optional_tracker_loss_gates(
        tmp_path, monkeypatch):
    """The experiment-owned launcher must not reintroduce pose-quality gates."""
    manager_path = Path(__file__).resolve().parents[1] / (
        "capture4/manage_mvgotrack.py")
    spec = importlib.util.spec_from_file_location(
        "precision_capture4_mvgotrack_manager", manager_path)
    assert spec is not None and spec.loader is not None
    manager = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(manager)
    remote = tmp_path / "remote"
    calibration = remote / "cam_param"
    calibration.mkdir(parents=True)
    values = {camera: [camera] for camera in manager.CAMERAS}
    (calibration / "intrinsics.json").write_text(json.dumps(values) + "\n")
    (calibration / "extrinsics.json").write_text(json.dumps(values) + "\n")
    monkeypatch.setattr(manager, "ROOT", remote)
    args = SimpleNamespace(
        endpoint="tcp://147.46.219.136:5591",
        mesh=tmp_path / "key.obj", object="key",
        init_pose=tmp_path / "T_world_key.txt",
        session=tmp_path / "session")

    command = manager._tracker_command(args)
    for option in ("--min-score", "--max-workspace-m", "--max-jump-m"):
        index = command.index(option)
        assert command[index + 1] == "0"


def test_same_trial_measurement_accepts_live_tracker_without_images(
        tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "manifest.json").write_text("{}")
    report = tmp_path / "postlift.json"
    report.write_text("{}")
    geometry = tmp_path / "task_geometry.json"
    geometry.write_text("{}")
    monkeypatch.setattr(
        same_trial_xy, "AssetPaths",
        lambda *_args, **_kwargs: SimpleNamespace(task_geometry=geometry))
    alignment = {
        "status": "diagnostic_metric_xy_correction",
        "tracker_pose": {"frame_ids": {"a": 1, "b": 2}},
    }
    tracker = SimpleNamespace(measure=lambda **_kwargs: alignment)
    runner = SimpleNamespace(
        calibration=SimpleNamespace(record={"camera_calibration": {}}),
        shared_root=tmp_path, mode=object(),
        active_attempt=SimpleNamespace(attempt_id="attempt", candidate_id="candidate"),
        _postlift_report_path=report)
    record = same_trial_xy.measure_preinsert_xy(
        runner=runner, raw_bundle=raw, backend=None,
        alignment_limits=object(), index=0,
        nominal_tip_height_error_m=.01,
        xy_estimator="mvgotrack", mvgotrack=tracker)
    assert record["alignment"] is alignment
    assert record["camera_input_policy"] == {
        "method": "continuous_tracker_frames", "camera_ids": ["a", "b"],
        "scope": "no_socket_residual_camera_selection"}
    assert record["vlm_observations"] == []


def test_failed_trial_carries_executed_tracker_shift_and_final_residual(
        tmp_path):
    attempt = tmp_path / "attempt"
    observations = attempt / "same_trial_xy" / "observations"
    shifts = attempt / "same_trial_xy" / "shifts" / "000"
    observations.mkdir(parents=True)
    shifts.mkdir(parents=True)
    (observations / "000.json").write_text(json.dumps({
        "attempt_id": "attempt_1", "candidate_id": "table/1/000",
        "xy_estimator": "mvgotrack", "alignment": {
            "status": "diagnostic_metric_xy_correction",
            "xy_source": "mvgotrack_6d_pose",
            "xy_correction_socket_m": [-.006, .0025],
            "inlier_cameras": ["a", "b", "c", "d"],
        }}))
    (observations / "001.json").write_text(json.dumps({
        "attempt_id": "attempt_1", "candidate_id": "table/1/000",
        "xy_estimator": "mvgotrack", "alignment": {
            "status": "diagnostic_metric_xy_correction",
            "xy_source": "mvgotrack_6d_pose",
            "xy_correction_socket_m": [-.0001, -.00005],
            "inlier_cameras": ["a", "b", "c", "d"],
        }}))
    (shifts / "report.json").write_text(json.dumps({
        "schema": "precision_insertion_same_trial_xy_shift_v2",
        "attempt_id": "attempt_1", "candidate_id": "table/1/000",
        "increment_socket_m": [-.006, .0025],
    }))

    result = _saved_mvgotrack_next_trial_alignment(
        attempt_dir=attempt, attempt_id="attempt_1",
        candidate_id="table/1/000")

    np.testing.assert_allclose(
        result["executed_same_trial_increment_socket_m"], [-.006, .0025])
    np.testing.assert_allclose(
        result["final_tracked_residual_socket_m"], [-.0001, -.00005])
    np.testing.assert_allclose(
        result["bounded_xy_increment_socket_m"], [-.0061, .00245])
    assert result["xy_source"] == "mvgotrack_6d_pose"


def test_runtime_measurement_waits_for_frame_after_stopped_hold(monkeypatch):
    calls = []
    pose = SimpleNamespace(seq=13)

    class Subscriber:
        def newest_seq(self):
            return 12

        def wait_for_valid(self, **kwargs):
            calls.append(kwargs)
            return pose

    runner = object()
    runtime = mvgotrack_runtime.MVGoTrackRuntime(
        mvgotrack_runtime.MVGoTrackRuntimeConfig(
            endpoint="tcp://127.0.0.1:5591", ssh_host="capture4",
            ssh_port=77, remote_manager=Path("/manager"),
            remote_session_root=Path("/sessions"), timeout_s=4.),
        runner=runner)
    runtime._subscriber = Subscriber()
    runtime._last_seq = 8
    monkeypatch.setattr(
        mvgotrack_runtime, "alignment_from_tracker",
        lambda **kwargs: {"runner": kwargs["runner"],
                          "pose": kwargs["pose"]})
    result = runtime.measure(runner=runner)
    assert calls == [{"after_seq": 12, "timeout_s": 4.}]
    assert result == {"runner": runner, "pose": pose}


def test_runtime_initializes_capture4_from_accepted_foundpose_before_measurement(
        tmp_path, monkeypatch):
    mesh = tmp_path / "key.obj"
    mesh.write_text("v 0 0 0\n")
    runner = SimpleNamespace(
        output_dir=tmp_path / "run", shared_root=tmp_path, mode=object())
    observation = SimpleNamespace(
        family="cylinder", capture_id="key_capture_7", key_object="key",
        pose_world=np.diag([1., -1., -1., 1.]),
        source_capture_dir=tmp_path / "source_capture")
    prepared = SimpleNamespace(observation=observation)
    events = []

    class Pose:
        seq = 24
        pose_world = np.eye(4)
        calibration_session = None

        @staticmethod
        def to_record():
            return {"schema": "forgehand.tracked_pose.v1", "seq": 24}

    class Subscriber:
        def __init__(self, endpoint, expected_object, journal_path=None):
            events.append(("subscriber", endpoint, expected_object))
            self.closed = False
            self.journal_path = journal_path

        @staticmethod
        def newest_seq():
            return 21

        def wait_for_valid(self, **kwargs):
            events.append(("wait", kwargs))
            return Pose()

        def close(self):
            self.closed = True
            events.append(("subscriber_close",))

    monkeypatch.setattr(mvgotrack_runtime, "MVGoTrackSubscriber", Subscriber)
    monkeypatch.setattr(
        mvgotrack_runtime, "AssetPaths",
        lambda *_args, **_kwargs: SimpleNamespace(
            raw_mesh=lambda object_name: mesh))
    runtime = mvgotrack_runtime.MVGoTrackRuntime(
        mvgotrack_runtime.MVGoTrackRuntimeConfig(
            endpoint="tcp://capture4:5591", ssh_host="capture4",
            ssh_port=77, remote_manager=Path("/manager"),
            remote_session_root=Path("/sessions"), timeout_s=4.),
        runner=runner)

    def fake_ssh(*args, check=True):
        events.append(("ssh", args, check))
        return SimpleNamespace(stdout=(
            '{"ok": true, "frame_index": 23}\n'
            if "start-or-reinit" in args else "tracker ready\n"))

    def fake_scp(source, destination):
        events.append(("scp", Path(source).name, destination))

    monkeypatch.setattr(runtime, "_ssh", fake_ssh)
    monkeypatch.setattr(runtime, "_scp", fake_scp)
    runtime.initialize(prepared)

    local = runner.output_dir / "mvgotrack" / "init_key_capture_7"
    np.testing.assert_allclose(
        np.loadtxt(local / "T_world_key.txt"), observation.pose_world)
    metadata = json.loads((local / "initialization.json").read_text())
    assert metadata["pose_source"] == "accepted_sam3_foundpose_tabletop"
    assert metadata["key_object"] == "key"
    assert (local / "key.obj").read_bytes() == mesh.read_bytes()
    assert json.loads((local / "first_pose.json").read_text())["seq"] == 24
    assert events[0] == ("subscriber", "tcp://capture4:5591", "key")
    assert runtime._subscriber.journal_path == (
        runner.output_dir / "mvgotrack/mvgotrack_pose_stream.jsonl")
    assert ("wait", {"after_seq": 23, "timeout_s": 4.}) in events
    start = [row for row in events
             if row[0] == "ssh" and "start-or-reinit" in row[1]]
    assert len(start) == 1
    assert start[0][1][0:2] == ("/manager", "start-or-reinit")
    assert runtime._initialized_capture_id == "key_capture_7"
    assert runtime._last_seq == 24

    runtime.close()
    assert any(row[0] == "ssh" and row[1][1] == "stop" for row in events)
    assert ("subscriber_close",) in events


def test_runtime_refuses_non_cylinder_initializer(tmp_path):
    runtime = mvgotrack_runtime.MVGoTrackRuntime(
        mvgotrack_runtime.MVGoTrackRuntimeConfig(
            endpoint="tcp://127.0.0.1:5591", ssh_host="capture4",
            ssh_port=77, remote_manager=Path("/manager"),
            remote_session_root=Path("/sessions"), timeout_s=4.),
        runner=SimpleNamespace(output_dir=tmp_path))
    prepared = SimpleNamespace(observation=SimpleNamespace(family="square"))
    with pytest.raises(ValueError, match="cylindrical key"):
        runtime.initialize(prepared)


def test_runtime_ssh_reports_capture4_stderr(monkeypatch):
    runtime = mvgotrack_runtime.MVGoTrackRuntime(
        mvgotrack_runtime.MVGoTrackRuntimeConfig(
            endpoint="tcp://127.0.0.1:5591", ssh_host="capture4",
            ssh_port=77, remote_manager=Path("/manager"),
            remote_session_root=Path("/sessions"), timeout_s=4.),
        runner=object())
    monkeypatch.setattr(
        mvgotrack_runtime.subprocess, "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=1, stdout="", stderr="remote reason\n"))
    with pytest.raises(RuntimeError, match="remote reason"):
        runtime._ssh("/manager", "start-or-reinit")


def test_runtime_overlaps_tracker_initialization_with_candidate_planning(
        tmp_path, monkeypatch):
    runtime = mvgotrack_runtime.MVGoTrackRuntime(
        mvgotrack_runtime.MVGoTrackRuntimeConfig(
            endpoint="tcp://127.0.0.1:5591", ssh_host="capture4",
            ssh_port=77, remote_manager=Path("/manager"),
            remote_session_root=Path("/sessions"), timeout_s=4.),
        runner=SimpleNamespace(output_dir=tmp_path))
    observation = SimpleNamespace(capture_id="key_capture_8")
    state = SimpleNamespace()
    observed = ObservedLiveKey(observation, state, tmp_path / "key")
    prepared = PreparedLiveKeyTrial(
        observation, state, SimpleNamespace(status="sampled_planning_pass"),
        tmp_path / "key")
    started = threading.Event()
    allow_first_pose = threading.Event()
    completed = threading.Event()

    def initialize(value):
        assert value is observed
        started.set()
        assert allow_first_pose.wait(2.)
        runtime._initialized_capture_id = value.observation.capture_id
        completed.set()

    monkeypatch.setattr(runtime, "initialize", initialize)
    runtime.begin_initialize(observed)
    assert started.wait(2.)
    assert not completed.is_set()
    # Candidate planning may run here while capture4 waits for its first pose.
    planning_result = "sampled_planning_pass"
    assert planning_result == prepared.preflight.status
    allow_first_pose.set()
    runtime.await_initialized(prepared)
    assert completed.is_set()
    runtime.close()


def test_checkpoint_reinit_uses_measured_fk_delta_and_post_bootstrap_frame(
        tmp_path, monkeypatch):
    nominal = np.eye(4)
    nominal[:3, 3] = [.5, .1, .2]
    runner = SimpleNamespace(
        output_dir=tmp_path / "run",
        calibration=SimpleNamespace(record={"c2r": np.eye(4).tolist()}),
        _postlift_preflight=SimpleNamespace(
            targets=SimpleNamespace(T_robot_key_preinsert=nominal)))
    states = iter((SimpleNamespace(full_q=np.array([0.])),
                   SimpleNamespace(full_q=np.array([.01]))))

    class Planner:
        @staticmethod
        def fk_wrist(q):
            value = np.eye(4)
            value[0, 3] = float(q[0])
            return value

    first_T = nominal.copy()
    first_T[:3, 3] += [.002, -.001, 0.]
    second_T = first_T.copy()
    second_T[0, 3] += .01

    waits = []

    class Subscriber:
        @staticmethod
        def newest_seq():
            return 30

        @staticmethod
        def wait_for_valid(**kwargs):
            waits.append(kwargs)
            raise AssertionError("exact checkpoint optimizer pose must be used")

    runtime = mvgotrack_runtime.MVGoTrackRuntime(
        mvgotrack_runtime.MVGoTrackRuntimeConfig(
            endpoint="tcp://127.0.0.1:5591", ssh_host="capture4",
            ssh_port=77, remote_manager=Path("/manager"),
            remote_session_root=Path("/sessions"), timeout_s=4.,
            reinitialize_at_checkpoint=True),
        runner=runner, planner=Planner(), read_state=lambda: next(states))
    runtime._subscriber = Subscriber()
    runtime._remote_session = Path("/remote/session")
    runtime._remote_mesh = Path("/remote/session/key.obj")
    runtime._tracked_object = "key"
    manager_results = iter((
        {"ok": True, "frame_index": 40, "t": 100.,
         "T_w_o": first_T.tolist(),
         "bootstrap": [{"fit_status": "converged", "score": .7}]},
        {"ok": True, "frame_index": 50, "t": 101.,
         "T_w_o": second_T.tolist(),
         "bootstrap": [{"fit_status": "converged", "score": .8}]},
    ))
    monkeypatch.setattr(runtime, "_scp", lambda *_args: None)
    monkeypatch.setattr(runtime, "_ssh", lambda *_args, **_kwargs:
                        SimpleNamespace(stdout=json.dumps(
                            next(manager_results)) + "\n"))
    monkeypatch.setattr(
        mvgotrack_runtime, "alignment_from_tracker",
        lambda **kwargs: {"seq": kwargs["pose"].seq})

    assert runtime.measure(runner=runner) == {"seq": 40}
    assert runtime.measure(runner=runner) == {"seq": 50}
    assert waits == []
    first_prediction = np.loadtxt(
        runner.output_dir / "mvgotrack/checkpoint_reinitializations/000/"
        "T_world_key_prediction.txt")
    second_prediction = np.loadtxt(
        runner.output_dir / "mvgotrack/checkpoint_reinitializations/001/"
        "T_world_key_prediction.txt")
    np.testing.assert_allclose(first_prediction, nominal)
    # Re-optimization output is a measurement, not the next initialization
    # prior.  Propagate the fixed planned anchor with measured wrist motion so
    # a bad visual fit cannot recursively move the following bootstrap.
    expected_second = np.eye(4)
    expected_second[0, 3] = .01
    expected_second = expected_second @ nominal
    np.testing.assert_allclose(second_prediction, expected_second)
    first_result = json.loads((
        runner.output_dir / "mvgotrack/checkpoint_reinitializations/000/"
        "result.json").read_text())
    assert first_result["pose_source"] == (
        "exact_stopped_frame_multiview_optimization")
    assert first_result["tracker_pose"]["score"] == .7


def test_checkpoint_reinit_appends_after_prior_trial_directories(
        tmp_path, monkeypatch):
    nominal = np.eye(4)
    nominal[:3, 3] = [.4, -.1, .3]
    runner = SimpleNamespace(
        output_dir=tmp_path / "run",
        calibration=SimpleNamespace(record={"c2r": np.eye(4).tolist()}),
        _postlift_preflight=SimpleNamespace(
            targets=SimpleNamespace(T_robot_key_preinsert=nominal)))
    root = runner.output_dir / "mvgotrack/checkpoint_reinitializations"
    (root / "000").mkdir(parents=True)
    (root / "001").mkdir()

    class Planner:
        @staticmethod
        def fk_wrist(_q):
            return np.eye(4)

    pose = SimpleNamespace(
        seq=12, pose_world=nominal, calibration_session=None,
        to_record=lambda: {"seq": 12, "T": nominal.tolist()})
    subscriber = SimpleNamespace(
        newest_seq=lambda: 10,
        wait_for_valid=lambda **_kwargs: pose)
    runtime = mvgotrack_runtime.MVGoTrackRuntime(
        mvgotrack_runtime.MVGoTrackRuntimeConfig(
            endpoint="tcp://127.0.0.1:5591", ssh_host="capture4",
            ssh_port=77, remote_manager=Path("/manager"),
            remote_session_root=Path("/sessions"), timeout_s=4.,
            reinitialize_at_checkpoint=True),
        runner=runner, planner=Planner(),
        read_state=lambda: SimpleNamespace(full_q=np.array([0.])))
    runtime._subscriber = subscriber
    runtime._remote_session = Path("/remote/session")
    runtime._remote_mesh = Path("/remote/session/key.obj")
    runtime._tracked_object = "key"
    monkeypatch.setattr(runtime, "_scp", lambda *_args: None)
    monkeypatch.setattr(
        runtime, "_ssh", lambda *_args, **_kwargs: SimpleNamespace(
            stdout=json.dumps({"frame_index": 11}) + "\n"))
    monkeypatch.setattr(
        mvgotrack_runtime, "alignment_from_tracker",
        lambda **kwargs: {"seq": kwargs["pose"].seq})

    assert runtime.measure(runner=runner) == {"seq": 12}
    assert (root / "002/result.json").is_file()
    assert runtime._checkpoint_index == 3
