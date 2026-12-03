"""Measured clear-view gate and the ordered post-release return."""

from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodex.utils.robot_config import (  # noqa: E402
    CLEAR_VIEW_J0_OFFSET_RAD, FR3_CLEAR_VIEW, FR3_INIT, INSPIRE_INIT)
from autodex.utils.sync import convert_inspire_raw  # noqa: E402
from precision_insertion.clear_view import ClearViewForPerception  # noqa: E402
from precision_insertion.live_robot_state import LiveRobotState  # noqa: E402
from precision_insertion.repose_preflight import ReposeHeldPreflight  # noqa: E402
from precision_insertion.repose_release import ReposeReleasePreflight  # noqa: E402


def test_oct12_mount_profile_pose_is_compact_and_points_palm_down():
    from yourdfpy import URDF

    # This is the historical right-angle-mount profile pose.  It is kept
    # local to this compatibility check; current ZeroDex runs load their
    # measured straight-mount pose from clear_view_arm_q.json instead of
    # mutating AutoDex's process-global FR3_CLEAR_VIEW default.
    oct12_clear_view = FR3_INIT.copy()
    oct12_clear_view[0] += CLEAR_VIEW_J0_OFFSET_RAD
    oct12_clear_view[1:] = np.array([
        -0.3248, -0.1545, -2.2500, 0.7929, 1.6115, -0.5782])
    mount = (Path(__file__).resolve().parents[3] / "autodex" / "planner" /
             "src" / "curobo" / "content" / "assets" / "robot" /
             "fr3_inspire_description" / "fr3_inspire_oct12_mount.urdf")
    robot = URDF.load(str(mount), build_scene_graph=True, load_meshes=False)
    joints = np.r_[oct12_clear_view, INSPIRE_INIT]
    robot.update_cfg(dict(zip((joint.name for joint in robot.actuated_joints),
                              joints)))
    hand = robot.get_transform("base_link", robot.base_link)
    tip = robot.get_transform("hand_tcp", robot.base_link)
    link7 = robot.get_transform("fr3_link7", robot.base_link)
    assert np.isclose(oct12_clear_view[0],
                      FR3_INIT[0] + CLEAR_VIEW_J0_OFFSET_RAD)
    assert abs(oct12_clear_view[3] - FR3_INIT[3]) < 0.10
    assert hand[1, 3] < -0.18 and hand[2, 3] > 0.45
    assert hand[2, 1] < -0.95  # Inspire palm normal in the robot base frame
    assert -hand[0, 2] > 0.8  # fingers still extend away from the robot
    extension = tip[:3, 3] - link7[:3, 3]
    assert extension[0] / np.linalg.norm(extension) > 0.75


def _fixture():
    actual = {"arm": np.asarray(FR3_CLEAR_VIEW).copy() + .2,
              "raw": np.full(6, 500.), "velocity": np.zeros(7)}
    events = []

    class Executor:
        arm_dof = 7
        hand_name = "inspire"

        def home(self, *, clear_view):
            assert clear_view is True
            events.append("initial_home")
            actual["arm"] = np.asarray(FR3_CLEAR_VIEW).copy()
            actual["raw"] = np.full(6, 1000.)

    def read_state():
        now = time.time()
        raw = actual["raw"].copy()
        return LiveRobotState(
            np.r_[actual["arm"], convert_inspire_raw(raw[None])[0]],
            actual["velocity"].copy(), now, now, 10., now,
            raw, raw.copy(), 0., np.zeros(6))

    guard = ClearViewForPerception(Executor(), read_state, .1, 20., .05, 1.)
    return guard, actual, events


def test_clear_view_rejects_xarm_executor_before_any_motion():
    guard, _, _ = _fixture()
    guard.executor.arm_dof = 6
    with pytest.raises(TypeError, match="7-DOF FrankaExecutor"):
        ClearViewForPerception(guard.executor, guard.read_state,
                               .1, 20., .05, 1.)


def test_initial_home_and_each_key_capture_require_measured_open_clear_view():
    guard, actual, events = _fixture()
    with pytest.raises(ValueError, match="not at clear view"):
        guard.before_key_capture()
    guard.prepare_initial()
    assert events == ["initial_home"]
    assert np.allclose(guard.before_key_capture().full_q[7:], INSPIRE_INIT)
    actual["raw"][:] = 500.
    with pytest.raises(ValueError, match="not open"):
        guard.before_key_capture()
    actual["raw"][:] = 1000.
    actual["arm"][0] += .1
    with pytest.raises(ValueError, match="not at clear view"):
        guard.before_key_capture()
    assert events == ["initial_home"]  # no unsafe free-space home on retry


def test_initial_clear_view_does_not_resubmit_motion_when_already_parked():
    guard, actual, events = _fixture()
    actual["arm"] = np.asarray(FR3_CLEAR_VIEW).copy() + .003
    actual["raw"][:] = 1000.
    measured = guard.prepare_initial()
    assert events == []
    assert np.allclose(measured.full_q[:7], actual["arm"])


def test_release_waits_for_measured_hand_motors_to_finish_opening():
    guard, actual, _ = _fixture()
    expected = np.r_[actual["arm"], INSPIRE_INIT]
    actual["raw"][:] = 500.
    original = guard.read_state
    reads = 0

    def delayed_state():
        nonlocal reads
        reads += 1
        if reads == 2:
            actual["raw"][:] = 1000.
        return original()

    guard.read_state = delayed_state
    guard.wait_for_open_hand(expected, phase="test_release")
    assert reads == 2


def test_held_waypoint_accepts_blocked_fingers_but_checks_arm_and_open_release():
    guard, actual, _ = _fixture()
    expected = np.r_[actual["arm"].copy(), INSPIRE_INIT]
    measured = guard._verify_held_endpoint(expected, phase="held_test")
    assert np.max(np.abs(measured.full_q[7:] - expected[7:])) > .05
    with pytest.raises(ValueError, match="not fully open"):
        guard._verify_release_waypoint(
            expected, phase="release_test", require_open=True)
    actual["arm"][0] += .06
    with pytest.raises(ValueError, match="measured arm missed"):
        guard._verify_held_endpoint(expected, phase="held_test")


def test_only_empty_hand_clear_view_retract_uses_clear_view_endpoint_tolerance():
    guard, actual, _ = _fixture()
    guard.executor.completion_max_path_error_rad = .04
    guard.executor._convert = lambda _q: np.full(6, 1000.)
    observed = []
    guard.executor.follow_joint_trajectory = lambda *_a, **_k: observed.append(
        guard.executor.completion_max_path_error_rad)
    start = np.r_[actual["arm"], INSPIRE_INIT]
    clear = np.r_[FR3_CLEAR_VIEW, INSPIRE_INIT]
    guard._follow_autodex(np.vstack([start, clear]))
    assert observed == [.05]
    assert guard.executor.completion_max_path_error_rad == .04
    guard._follow_autodex(np.vstack([start, start + .01]))
    assert observed[-1] == .04


def test_supported_descent_uses_stock_force_stop_and_keeps_hand_closed_if_early():
    guard, actual, events = _fixture()
    start = np.r_[actual["arm"], INSPIRE_INIT]
    end = start.copy()
    end[0] += .02
    path = np.vstack([start, end])

    def wrist(q):
        pose = np.eye(4)
        pose[0, 3] = q[0]
        return pose

    planner = SimpleNamespace(fk_wrist=wrist)
    guard.executor.get_wrist_pose = lambda: wrist(actual["arm"])

    def follow(_arm, **kwargs):
        events.append(("descent", kwargs["stop_wrench_z"]))

    guard.executor._follow = follow
    with pytest.raises(RuntimeError, match="stopped before"):
        guard.follow_supported_descent(path, planner=planner)
    assert events == [("descent", 12.0)]
    assert np.array_equal(actual["arm"], start[:7])

    def finish(_arm, **kwargs):
        events.append(("descent", kwargs["stop_wrench_z"]))
        actual["arm"] = end[:7].copy()

    guard.executor._follow = finish
    guard.follow_supported_descent(path, planner=planner)
    assert events[-1] == ("descent", 12.0)

    def contact(_arm, **kwargs):
        events.append(("descent", kwargs["stop_wrench_z"]))
        guard.executor._last_stop_on_contact = True

    actual["arm"] = start[:7].copy()
    guard.executor._follow = contact
    measured = guard.follow_supported_descent(path, planner=planner)
    assert np.array_equal(measured.full_q[:7], start[:7])


def test_failed_trial_release_opens_ascends_then_retracts_before_recapture():
    guard, actual, events = _fixture()
    low = np.r_[actual["arm"], INSPIRE_INIT]
    high = low.copy()
    high[0] += .04
    parked = np.r_[FR3_CLEAR_VIEW, INSPIRE_INIT]
    plan = ReposeReleasePreflight(
        "nominal_release_exit_path_pass_drop_unobserved",
        np.vstack([low, high]), np.vstack([high, parked]),
        {"sampled_clear": True}, (), INSPIRE_INIT.copy(),
        np.asarray(FR3_CLEAR_VIEW).copy())

    def open_hand(q):
        assert np.array_equal(q, INSPIRE_INIT)
        events.append("open")
        actual["raw"][:] = 1000.

    def follow(path):
        events.append("ascend" if len(events) == 1 else "retract")
        actual["arm"] = path[-1, :7].copy()

    guard.finish_planned_release_exit(
        release_plan=plan, open_hand=open_hand,
        follow_joint_trajectory=follow)
    assert events == ["open", "ascend", "retract"]
    guard.before_key_capture()


def test_contact_stopped_release_opens_on_audited_lift_suffix():
    guard, actual, events = _fixture()
    low = np.r_[actual["arm"] - .02, INSPIRE_INIT]
    contact = np.r_[actual["arm"], INSPIRE_INIT]
    high = np.r_[actual["arm"] + .02, INSPIRE_INIT]
    parked = np.r_[FR3_CLEAR_VIEW, INSPIRE_INIT]
    plan = ReposeReleasePreflight(
        "nominal_release_exit_path_pass_drop_unobserved",
        np.vstack([low, contact, high]), np.vstack([high, parked]),
        {"sampled_clear": True}, (), INSPIRE_INIT.copy(),
        np.asarray(FR3_CLEAR_VIEW).copy())

    def release(_plan, *, open_to_init):
        assert open_to_init is True
        events.append("open")
        actual["raw"][:] = 1000.

    def follow(path, *, hand_traj):
        assert np.allclose(hand_traj, 1000.)
        events.append(("follow", len(path)))
        actual["arm"] = path[-1, :7].copy()

    guard.executor.release = release
    guard.executor._convert = lambda _q: np.full(6, 1000.)
    guard.executor.follow_joint_trajectory = follow
    guard.finish_contact_stopped_release_exit_with_autodex(
        release_plan=plan)
    assert events == ["open", ("follow", 2), ("follow", 2)]
    guard.before_key_capture()


def test_release_exit_rejects_wrong_start_and_unchecked_plan_without_motion():
    guard, actual, events = _fixture()
    actual["arm"] += .2
    low = np.r_[FR3_CLEAR_VIEW + .2, INSPIRE_INIT]
    high = low.copy()
    high[0] += .04
    parked = np.r_[FR3_CLEAR_VIEW, INSPIRE_INIT]
    good = ReposeReleasePreflight(
        "nominal_release_exit_path_pass_drop_unobserved",
        np.vstack([low, high]), np.vstack([high, parked]),
        {"sampled_clear": True}, (), INSPIRE_INIT.copy(),
        np.asarray(FR3_CLEAR_VIEW).copy())
    with pytest.raises(ValueError, match="missed the release-exit waypoint"):
        guard.finish_planned_release_exit(
            release_plan=good, open_hand=lambda _: events.append("open"),
            follow_joint_trajectory=lambda _: events.append("move"))
    assert events == []
    unchecked = ReposeReleasePreflight(
        good.status, good.post_release_lift_trajectory,
        good.retract_trajectory, {"sampled_clear": False}, (),
        good.release_hand_q, good.retreat_goal_arm_q)
    with pytest.raises(ValueError, match="geometry audit"):
        guard.finish_planned_release_exit(
            release_plan=unchecked, open_hand=lambda _: events.append("open"),
            follow_joint_trajectory=lambda _: events.append("move"))
    assert events == []


def test_missed_grasp_reset_keeps_tabletop_key_without_phantom_release_pose():
    guard, actual, events = _fixture()
    plan = SimpleNamespace(success=True)
    planner = object()
    scene = {"mesh": {
        "target": {"file_path": "/key.obj", "pose": [0, 0, 0]},
        "fixture_socket": {"file_path": "/socket.obj"},
    }}

    def release(received, *, open_to_init):
        assert received is plan and open_to_init is True
        events.append("AutoDex.release")
        actual["raw"][:] = 1000.

    def reset(received, received_planner, world, *, missed_grasp):
        assert received is plan and received_planner is planner
        assert missed_grasp is True
        assert world["mesh"]["fixture_socket"] == scene["mesh"]["fixture_socket"]
        assert world["mesh"]["target"] == scene["mesh"]["target"]
        assert "failed_grasp_original_key" not in world["mesh"]
        events.append("AutoDex.reset")
        actual["arm"] = np.asarray(FR3_CLEAR_VIEW).copy()

    guard.executor.release = release
    guard.executor.reset = reset
    guard.prepare_failed_grasp_for_capture(
        pickup_plan=plan, planner=planner, trial_scene=scene)
    assert events == ["AutoDex.release", "AutoDex.reset"]
    assert scene["mesh"]["target"]["pose"] == [0, 0, 0]
    guard.before_key_capture()


def test_missed_grasp_reset_failure_cannot_start_key_capture():
    guard, _, events = _fixture()
    guard.executor.release = lambda *_args, **_kwargs: events.append("release")

    def reset(*_args, **_kwargs):
        raise RuntimeError("AutoDex reset preflight rejected")

    guard.executor.reset = reset
    with pytest.raises(RuntimeError, match="preflight rejected"):
        guard.prepare_failed_grasp_for_capture(
            pickup_plan=SimpleNamespace(success=True), planner=object(),
            trial_scene={"mesh": {"target": {}, "fixture_socket": {}}})
    assert events == ["release"]
    with pytest.raises(ValueError, match="not at clear view"):
        guard.before_key_capture()


def test_planned_release_uses_stock_executor_hand_trajectory():
    guard, actual, events = _fixture()
    low = np.r_[actual["arm"], INSPIRE_INIT]
    high = low.copy()
    high[0] += .04
    parked = np.r_[FR3_CLEAR_VIEW, INSPIRE_INIT]
    plan = ReposeReleasePreflight(
        "nominal_release_exit_path_pass_drop_unobserved",
        np.vstack([low, high]), np.vstack([high, parked]),
        {"sampled_clear": True}, (), INSPIRE_INIT.copy(),
        np.asarray(FR3_CLEAR_VIEW).copy())

    def release(received, *, open_to_init):
        assert received is None and open_to_init is True
        events.append("AutoDex.release")
        actual["raw"][:] = 1000.

    def follow(path, *, hand_traj):
        assert path.shape == (2, 13)
        assert hand_traj.shape == (2, 6)
        assert np.all(hand_traj == 1000.)
        events.append("AutoDex.follow")
        actual["arm"] = path[-1, :7].copy()

    guard.executor.release = release
    guard.executor._convert = lambda _q: np.full(6, 1000.)
    guard.executor.follow_joint_trajectory = follow
    guard.finish_planned_release_exit_with_autodex(release_plan=plan)
    assert events == ["AutoDex.release", "AutoDex.follow", "AutoDex.follow"]
    guard.before_key_capture()


def test_failed_insertion_return_uses_stock_held_motion_then_release():
    guard, actual, events = _fixture()
    start = guard.read_state().full_q.copy()
    mid = start.copy()
    mid[0] += .04
    low = mid.copy()
    low[0] += .04
    open_low = low.copy()
    open_low[7:] = INSPIRE_INIT
    high = open_low.copy()
    high[0] += .04
    parked = np.r_[FR3_CLEAR_VIEW, INSPIRE_INIT]
    held = ReposeHeldPreflight(
        "sampled_held_path_pass_release_unplanned",
        np.vstack([start, start]), np.vstack([start, mid]),
        np.vstack([mid, low]), {"sampled_clear": True}, (), np.eye(4),
        .04, start[7:].copy(), "measured")
    release_plan = ReposeReleasePreflight(
        "nominal_release_exit_path_pass_drop_unobserved",
        np.vstack([open_low, high]), np.vstack([high, parked]),
        {"sampled_clear": True}, (), INSPIRE_INIT.copy(),
        np.asarray(FR3_CLEAR_VIEW).copy())

    def follow(path, *, hand_traj):
        events.append("held" if hand_traj[-1, 0] == 500 else "open_exit")
        actual["arm"] = path[-1, :7].copy()
        actual["raw"] = hand_traj[-1].copy()

    def release(_plan, *, open_to_init):
        assert open_to_init
        events.append("release")
        actual["raw"][:] = 1000.

    guard.executor._convert = lambda q: (
        np.full(6, 1000.) if np.allclose(q, INSPIRE_INIT)
        else np.full(6, 500.))
    guard.executor.follow_joint_trajectory = follow
    guard.executor.release = release
    feedback = []
    guard.complete_failed_insertion_return_with_autodex(
        held_plan=held, release_plan=release_plan,
        evidence_sink=feedback)
    assert events == ["held", "held", "release", "open_exit", "open_exit"]
    assert [row["name"] for row in feedback] == [
        "withdrawn_hold", "held_transfer", "held_descent", "release_open",
        "post_release_lift", "post_release_retract"]
    np.testing.assert_allclose(feedback[-1]["state"]["full_q"][:7],
                               FR3_CLEAR_VIEW)
    guard.before_key_capture()
