from types import SimpleNamespace

import numpy as np

import run_bread_transfer as runtime
from run_bread_transfer import _execute_plan


class _Executor:
    def __init__(self):
        self.calls = []

    def set_speed_profile_planner(self, planner):
        self.calls.append(("speed_planner", planner))

    def execute(self, *_args, **kwargs):
        self.calls.append(("pickup", kwargs["skip_lift"], kwargs["start_from_current"]))
        return np.array([0.42])

    def execute_lift(self, trajectory, grasp_q):
        self.calls.append(("held_motion", float(trajectory[0, 0]), float(grasp_q[0])))

    def release(self, *_args, **kwargs):
        self.calls.append(("release", kwargs["open_to_init"]))

    def get_hand_qpos(self):
        self.calls.append(("read_open",))
        return np.array([0.0]), "fake_open_state"

    def follow_joint_trajectory(self, arm, hand):
        self.calls.append(("open_motion", float(arm[0, 0]), float(hand[0, 0])))

    def set_speed_profile_object(self, scene):
        self.calls.append(("speed_released", scene))


def test_execution_order_follows_preflighted_holder_axes_then_releases():
    executor = _Executor()
    pickup = SimpleNamespace(
        traj=np.zeros((2, 8)), wrist_se3=np.eye(4))
    plan = SimpleNamespace(
        pickup=pickup,
        scene_pickup={"name": "pickup"},
        extraction=np.full((2, 8), 1.0),
        transfer=np.full((2, 8), 2.0),
        nominal_descent=np.full((2, 8), 3.0),
        nominal_retreat=np.full((2, 8), 4.0),
        retract=np.full((2, 8), 5.0),
        scene_released={"name": "released"},
    )

    result = _execute_plan(executor=executor, planner="planner", plan=plan)

    assert [row["stage"] for row in result["stages"]] == [
        "pickup_close",
        "source_holder_axis_extraction",
        "transfer_to_target_preplacement",
        "target_holder_axis_descent",
        "release",
        "target_holder_axis_retreat",
        "clear_view_retract",
    ]
    assert [call[0] for call in executor.calls] == [
        "speed_planner",
        "pickup",
        "held_motion",
        "held_motion",
        "held_motion",
        "release",
        "read_open",
        "open_motion",
        "speed_released",
        "open_motion",
    ]
    assert result["open_hand_source"] == "fake_open_state"


def test_online_observation_replans_correction_descent_and_retreat(monkeypatch):
    class CorrectionExecutor(_Executor):
        def __init__(self):
            super().__init__()
            self.hand_reads = 0

        def get_arm_qpos(self):
            self.calls.append(("read_arm",))
            return np.zeros(7)

        def get_hand_qpos(self):
            self.hand_reads += 1
            self.calls.append(("read_hand", self.hand_reads))
            value = 0.42 if self.hand_reads == 1 else 0.0
            return np.array([value]), "fake_state"

    correction_traj = np.full((2, 8), 6.0)
    descent = np.full((2, 8), 7.0)
    retreat = np.full((2, 8), 8.0)
    correction = SimpleNamespace(
        trajectory=correction_traj,
        to_record=lambda: {"schema": "bread_preplacement_correction_v1"})
    monkeypatch.setattr(
        runtime, "plan_preplacement_correction", lambda **_kwargs: correction)
    monkeypatch.setattr(
        runtime, "plan_target_axis_descent", lambda **_kwargs: descent)
    monkeypatch.setattr(
        runtime, "plan_target_axis_retreat", lambda **_kwargs: retreat)

    executor = CorrectionExecutor()
    pickup = SimpleNamespace(
        traj=np.zeros((2, 8)), wrist_se3=np.eye(4))
    plan = SimpleNamespace(
        pickup=pickup, targets=SimpleNamespace(
            T_robot_bread_preplacement=np.eye(4)),
        scene_pickup={"name": "pickup"},
        extraction=np.full((2, 8), 1.0),
        transfer=np.full((2, 8), 2.0),
        nominal_descent=np.full((2, 8), 3.0),
        nominal_retreat=np.full((2, 8), 4.0),
        retract=np.full((2, 8), 5.0),
        scene_released={"name": "released"})
    result = _execute_plan(
        executor=executor, planner="planner", plan=plan,
        observe_held_bread_pose=lambda: np.eye(4))
    stages = [row["stage"] for row in result["stages"]]
    assert "observe_held_bread_at_preplacement" in stages
    assert "execute_full_se3_preplacement_correction" in stages
    assert "plan_corrected_target_holder_axis_descent" in stages
    assert "plan_corrected_target_holder_axis_retreat" in stages
    assert result["preplacement_correction"]["schema"] == (
        "bread_preplacement_correction_v1")
    held_values = [
        call[1] for call in executor.calls if call[0] == "held_motion"]
    assert held_values == [1.0, 2.0, 6.0, 7.0]
