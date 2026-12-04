"""No-hardware checks for the isolated xArm6 + Robotiq task-arm mode."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from precision_insertion.end_effector import (  # noqa: E402
    end_effector_spec, planner_end_effector_spec,
)
from precision_insertion.live_robot_state import (  # noqa: E402
    read_live_xarm_robotiq_state,
)
from precision_insertion.xarm_core import open_xarm_core  # noqa: E402
from precision_insertion.franka_core import FrankaFeedbackSettings  # noqa: E402


class _Arm:
    lock = nullcontext()

    def __init__(self):
        self.arm = SimpleNamespace(get_joint_states=lambda is_radian: (
            0, (np.arange(6, dtype=float) * 0.1, np.zeros(6), np.zeros(6))))


class _Hand:
    def get_data(self):
        return {
            "qpos": np.array([0.4]),
            "action": np.array([0.4]),
            "object_state": 2,
            "time": time.time(),
        }


def test_xarm_contract_uses_six_arm_and_one_gripper_joint(monkeypatch):
    monkeypatch.setenv("PRECISION_ROBOT_ARM", "xarm")
    monkeypatch.setenv("PRECISION_END_EFFECTOR", "robotiq_2f85")
    spec = end_effector_spec()
    assert (spec.robot_arm, spec.arm_dof, spec.hand_dof, spec.full_dof) == (
        "xarm", 6, 1, 7)
    planner = SimpleNamespace(
        _hand="xarm_robotiq_2f85", _n_arm=6,
        _robot_cfg={"kinematics": {"ee_link": "robotiq_85_base_link"}})
    assert planner_end_effector_spec(planner) == spec


def test_xarm_robotiq_feedback_is_measured_without_robot_motion(monkeypatch):
    monkeypatch.setenv("PRECISION_ROBOT_ARM", "xarm")
    monkeypatch.setenv("PRECISION_END_EFFECTOR", "robotiq_2f85")
    state = read_live_xarm_robotiq_state(
        arm=_Arm(), hand=_Hand(), max_arm_hand_skew_s=0.1,
        max_sample_age_s=0.1, max_arm_velocity_rad_s=0.1)
    np.testing.assert_allclose(state.full_q[:6], np.arange(6) * 0.1)
    np.testing.assert_allclose(state.full_q[6:], [0.4])
    assert state.end_effector == "robotiq_2f85"
    assert state.gripper_grasping is True


def test_xarm_core_accepts_injected_no_hardware_factories(monkeypatch):
    monkeypatch.setenv("PRECISION_ROBOT_ARM", "xarm")
    monkeypatch.setenv("PRECISION_END_EFFECTOR", "robotiq_2f85")

    class Planner:
        _n_arm = 6
        _hand = "xarm_robotiq_2f85"
        _robot_cfg = {"kinematics": {"ee_link": "robotiq_85_base_link"}}

    class Executor:
        arm_dof = 6
        hand_name = "robotiq_2f85"
        arm = _Arm()
        hand = _Hand()

        def set_speed_profile_planner(self, planner):
            self.planner = planner

        def home(self, *, clear_view):
            raise AssertionError("construction must not move the robot")

        def shutdown(self):
            self.closed = True

    feedback = FrankaFeedbackSettings(
        max_arm_hand_skew_s=0.1, max_hand_command_error_raw=30.0,
        max_arm_velocity_rad_s=0.1, max_sample_age_s=0.5)
    core = open_xarm_core(
        feedback, planner_factory=Planner, executor_factory=Executor)
    assert core.planner._n_arm == 6
    assert core.executor.arm_dof == 6
    core.close()
