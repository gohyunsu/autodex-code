from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from precision_insertion import successful_key_extraction as extraction  # noqa: E402
import recover_seated_successful_insertion as seated_recovery  # noqa: E402


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def test_seated_extraction_admits_saved_success(tmp_path):
    attempt = tmp_path / "attempt_1"
    attempt.mkdir()
    result = {"episode_id": "attempt_1", "status": "success",
              "success": True}
    admission = seated_recovery._seated_extraction_admission(attempt, result)
    assert admission == {
        "source": "saved_successful_attempt",
        "outcome_label_changed": False,
    }


def test_seated_extraction_admits_interrupted_post_release_attempt(tmp_path):
    attempt = tmp_path / "attempt_1"
    release = attempt / "socket_release_plan" / "report.json"
    release.parent.mkdir(parents=True)
    release.write_text("{}", encoding="utf-8")
    _write_json(attempt / "successful_key_extraction_deferred.json", {
        "schema": "precision_insertion_deferred_radial_extraction_v1",
        "attempt_id": "attempt_1",
        "planning_stage": "after_successful_release_and_clear_view",
        "release_plan": {"path": str(release),
                         "sha256": seated_recovery._sha(release)},
    })
    _write_json(attempt / "guarded_insertion_execution.json", {
        "attempt_id": "attempt_1", "completed_at_s": 123.0,
    })
    result = {"episode_id": "attempt_1", "status": "in_progress",
              "success": None}
    admission = seated_recovery._seated_extraction_admission(attempt, result)
    assert admission["source"] == "deferred_after_release_and_clear_view"
    assert admission["outcome_label_changed"] is False


def test_seated_extraction_rejects_changed_deferred_release(tmp_path):
    attempt = tmp_path / "attempt_1"
    release = attempt / "socket_release_plan" / "report.json"
    release.parent.mkdir(parents=True)
    release.write_text("{}", encoding="utf-8")
    _write_json(attempt / "successful_key_extraction_deferred.json", {
        "schema": "precision_insertion_deferred_radial_extraction_v1",
        "attempt_id": "attempt_1",
        "planning_stage": "after_successful_release_and_clear_view",
        "release_plan": {"path": str(release), "sha256": "0" * 64},
    })
    _write_json(attempt / "guarded_insertion_execution.json", {
        "attempt_id": "attempt_1", "completed_at_s": 123.0,
    })
    result = {"episode_id": "attempt_1", "status": "in_progress",
              "success": None}
    with np.testing.assert_raises_regex(ValueError, "digest changed"):
        seated_recovery._seated_extraction_admission(attempt, result)


def test_extraction_regrasps_withdraws_returns_releases_and_clears(
        tmp_path, monkeypatch):
    monkeypatch.setattr(
        extraction, "is_demo_completion_checked_executor", lambda _: True)
    actions = []
    speeds = []

    class Executor:
        _is_parallel_gripper = True
        _holding_object = False
        object_safety_speed_scale = .8
        _last_parallel_grasp_state = {"object_state": 2, "position": 166}

        def _convert(self, q):
            return np.asarray(q)

        def _follow(self, arm, hand_traj=None, speed=None):
            value = float(np.asarray(arm)[0, 0])
            actions.append({0.: "pickup", 1.: "withdraw",
                            2.: "transfer", 3.: "post_release_lift",
                            4.: "clear"}[value])
            speeds.append(speed)

        def _close_parallel_gripper(self):
            actions.append("close")
            return np.asarray([.5])

        def release(self, *_args, **_kwargs):
            actions.append("release")
            self._holding_object = False

        def stop_and_acknowledge(self):
            actions.append("stop")
            return {"acknowledged": True}

    executor = Executor()
    callback = extraction.StockSuccessfulKeyExtraction(
        executor=executor, planner=object(), read_state=lambda: object(),
        path_limits=object())
    paths = {name: np.full((2, 8), value) for name, value in {
        "pickup_approach": 0., "axis_withdrawal": 1.,
        "held_transfer": 2., "post_release_lift": 3.,
        "open_retract": 4.,
    }.items()}
    plan = tmp_path / "plan.json"
    plan.write_text("{}", encoding="utf-8")
    binding = tmp_path / "successful_key_extraction_deferred.json"
    binding.write_text("{}", encoding="utf-8")
    callback._prepared = extraction._PreparedExtraction(
        "attempt_1", plan, extraction._sha(plan), binding)
    plan_folder = tmp_path / "radial_plan"
    plan_folder.mkdir()
    radial_report = plan_folder / "report.json"
    radial_report.write_text("{}", encoding="utf-8")
    plan_options = {}

    def plan_extraction(attempt, withdrawal_travel_m, planner,
                        drop_bottom_clearance_m):
        plan_options.update(
            withdrawal_travel_m=withdrawal_travel_m,
            drop_bottom_clearance_m=drop_bottom_clearance_m)
        return radial_report, paths

    monkeypatch.setattr(seated_recovery, "_plan", plan_extraction)

    state = SimpleNamespace(to_record=lambda: {"measured": True})
    clear = SimpleNamespace(
        verify_state=lambda *_args, **_kwargs: state)
    runner = SimpleNamespace(
        active_attempt=SimpleNamespace(
            attempt_id="attempt_1", candidate_id="table/0/1"),
        _attempt_dir=tmp_path, session_sha256="a" * 64)
    live = SimpleNamespace(clear_view=clear)
    result = SimpleNamespace(
        status="success",
        decision=SimpleNamespace(action="session_success"))

    output = callback.execute(live=live, runner=runner, result=result)
    assert actions == ["pickup", "close", "withdraw", "transfer",
                       "release", "post_release_lift", "clear", "stop"]
    assert plan_options == {
        "withdrawal_travel_m": .100,
        "drop_bottom_clearance_m": .020,
    }
    assert speeds[-1] == .20
    assert output.is_file()
    assert executor._holding_object is False


def test_extraction_returns_open_to_clear_without_withdrawing_on_empty_close(
        tmp_path, monkeypatch):
    monkeypatch.setattr(
        extraction, "is_demo_completion_checked_executor", lambda _: True)
    actions = []

    class Executor:
        _is_parallel_gripper = True
        _holding_object = False
        object_safety_speed_scale = .8
        _last_parallel_grasp_state = {"object_state": 3, "position": 255}

        def _convert(self, q):
            return np.asarray(q)

        def _follow(self, arm, hand_traj=None, speed=None):
            actions.append(float(np.asarray(arm)[0, 0]))

        def _close_parallel_gripper(self):
            actions.append("close")
            return np.asarray([.8])

        def release(self, *_args, **_kwargs):
            actions.append("open")
            self._holding_object = False

        def stop_and_acknowledge(self):
            actions.append("stop")
            return {"acknowledged": True}

    executor = Executor()
    callback = extraction.StockSuccessfulKeyExtraction(
        executor=executor, planner=object(), read_state=lambda: object(),
        path_limits=object())
    paths = {name: np.full((2, 8), value) for name, value in {
        "pickup_approach": 0., "axis_withdrawal": 1.,
        "held_transfer": 2., "post_release_lift": 3.,
        "open_retract": 4.,
    }.items()}
    plan = tmp_path / "plan.json"
    plan.write_text("{}", encoding="utf-8")
    binding = tmp_path / "successful_key_extraction_deferred.json"
    binding.write_text("{}", encoding="utf-8")
    callback._prepared = extraction._PreparedExtraction(
        "attempt_1", plan, extraction._sha(plan), binding)
    plan_folder = tmp_path / "radial_plan"
    plan_folder.mkdir()
    radial_report = plan_folder / "report.json"
    radial_report.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        seated_recovery, "_plan",
        lambda attempt, withdrawal_travel_m, planner,
        drop_bottom_clearance_m: (radial_report, paths))
    runner = SimpleNamespace(
        active_attempt=SimpleNamespace(
            attempt_id="attempt_1", candidate_id="table/0/1"),
        _attempt_dir=tmp_path, session_sha256="a" * 64)
    result = SimpleNamespace(
        status="success",
        decision=SimpleNamespace(action="session_success"))
    live = SimpleNamespace(clear_view=SimpleNamespace(
        verify_state=lambda *_args, **_kwargs: SimpleNamespace(
            to_record=lambda: {"measured": True})))

    output = callback.execute(live=live, runner=runner, result=result)
    record = json.loads(output.read_text(encoding="utf-8"))
    assert record["status"] == (
        "seated_key_not_found_left_for_fresh_perception")

    # First 0.0 is the approach; the second is its open-hand reverse.  No
    # withdrawal/transfer value (1.0/2.0) may be commanded after an empty close.
    assert actions == [0.0, "close", "open", 0.0, "stop"]
    assert executor._holding_object is False
