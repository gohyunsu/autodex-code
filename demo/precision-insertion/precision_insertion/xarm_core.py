"""xArm6 + Robotiq runtime core for the bimanual precision rig."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Callable

from .assets import selected_robot_urdf
from .clear_view import ClearViewForPerception
from .end_effector import end_effector_spec
from .feedback_buffer import ExposureStateBuffer, RobotFeedbackSampler
from .franka_core import (
    FrankaFeedbackSettings, FrankaSamplingSettings,
    object_motion_speed_scale,
)
from .live_robot_state import LiveRobotState, read_live_xarm_robotiq_state
from .planner_factory import selected_fr3_planner_config_options
from .robotiq_remote import RobotiqRemote
from .timing_profile import timed


@dataclass
class XArmRuntimeCore:
    executor: object
    planner: object
    read_state: Callable[[], LiveRobotState]
    clear_view: ClearViewForPerception
    feedback: FrankaFeedbackSettings
    sampler: RobotFeedbackSampler | None = None
    _closed: bool = False

    def start_feedback_sampler(
        self, settings: FrankaSamplingSettings,
    ) -> RobotFeedbackSampler:
        if self._closed or self.sampler is not None:
            raise ValueError("xArm feedback sampler is closed or already running")
        buffer = ExposureStateBuffer(
            max_samples=settings.max_samples,
            max_bracket_span_s=settings.max_bracket_span_s,
            max_key_state_skew_s=settings.max_key_state_skew_s,
            max_arm_hold_drift_rad=settings.max_arm_hold_drift_rad,
            max_hand_hold_drift_raw=settings.max_hand_hold_drift_raw,
            max_arm_hand_skew_s=self.feedback.max_arm_hand_skew_s,
            max_hand_command_error_raw=self.feedback.max_hand_command_error_raw,
            max_arm_velocity_rad_s=self.feedback.max_arm_velocity_rad_s,
            max_sampling_hand_command_error_raw=(
                settings.max_sampling_hand_command_error_raw),
            max_sampling_arm_velocity_rad_s=(
                settings.max_sampling_arm_velocity_rad_s))

        def sample_state() -> LiveRobotState:
            return read_live_xarm_robotiq_state(
                arm=self.executor.arm, hand=self.executor.hand,
                max_arm_hand_skew_s=self.feedback.max_arm_hand_skew_s,
                max_sample_age_s=self.feedback.max_sample_age_s,
                max_arm_velocity_rad_s=(
                    settings.max_sampling_arm_velocity_rad_s))

        sampler = RobotFeedbackSampler(
            buffer, sample_state, period_s=settings.period_s)
        sampler.start()
        try:
            sampler.wait_until_ready(timeout_s=settings.warmup_timeout_s)
        except BaseException:
            sampler.close()
            raise
        self.sampler = sampler
        return sampler

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.sampler is not None:
                with timed("cleanup.feedback_sampler_close",
                           phase="cleanup", kind="wait"):
                    self.sampler.close()
        finally:
            with timed("cleanup.xarm_executor_shutdown",
                       phase="cleanup", kind="io"):
                self.executor.shutdown()


def open_xarm_core(
    feedback: FrankaFeedbackSettings, *,
    executor_factory: Callable[[], object] | None = None,
    planner_factory: Callable[[], object] | None = None,
) -> XArmRuntimeCore:
    """Construct the xArm/Robotiq backend after explicit motion opt-in."""
    if not isinstance(feedback, FrankaFeedbackSettings):
        raise TypeError("xArm runtime needs explicit feedback settings")
    spec = end_effector_spec()
    if (spec.robot_arm, spec.name, spec.arm_dof) != (
            "xarm", "robotiq_2f85", 6):
        raise TypeError("xArm runtime requires xarm + robotiq_2f85 mode")
    mount_urdf = selected_robot_urdf()
    if not mount_urdf.is_file():
        raise FileNotFoundError(f"xArm/Robotiq URDF is missing: {mount_urdf}")
    if planner_factory is None:
        from autodex.planner import GraspPlanner

        planner_factory = lambda: GraspPlanner(
            **selected_fr3_planner_config_options(spec),
            hand=spec.planner_hand, robot_urdf_path=str(mount_urdf))
    planner = planner_factory()
    if (getattr(planner, "_n_arm", None) != 6 or
            getattr(planner, "_hand", None) != "xarm_robotiq_2f85"):
        raise TypeError("xArm runtime needs the xarm_robotiq_2f85 planner")

    if executor_factory is None:
        from autodex.executor import RealExecutor
        from paradex.io.robot_controller.xarm_controller import XArmController

        def executor_factory():
            arm = XArmController(os.environ.get(
                "PRECISION_XARM_IP", "192.168.1.196"))
            try:
                hand = RobotiqRemote()
                return RealExecutor(
                    arm_name="xarm", hand_name="robotiq_2f85",
                    arm_controller=arm, hand_controller=hand,
                    base_speed_scale=float(os.environ.get(
                        "PRECISION_XARM_BASE_SPEED_SCALE", "1.0")),
                    near_speed_scale=object_motion_speed_scale(),
                    held_speed_scale=object_motion_speed_scale())
            except BaseException:
                arm.end()
                raise

    executor = executor_factory()
    try:
        if (getattr(executor, "arm_dof", None) != 6 or
                getattr(executor, "hand_name", None) != "robotiq_2f85"):
            raise TypeError("xArm runtime needs a six-axis Robotiq executor")
        executor.set_speed_profile_planner(planner)

        def read_state() -> LiveRobotState:
            return read_live_xarm_robotiq_state(
                arm=executor.arm, hand=executor.hand,
                max_arm_hand_skew_s=feedback.max_arm_hand_skew_s,
                max_sample_age_s=feedback.max_sample_age_s,
                max_arm_velocity_rad_s=feedback.max_arm_velocity_rad_s)

        clear_view = ClearViewForPerception(
            executor=executor, read_state=read_state,
            max_arm_hand_skew_s=feedback.max_arm_hand_skew_s,
            max_hand_command_error_raw=feedback.max_hand_command_error_raw,
            max_arm_velocity_rad_s=feedback.max_arm_velocity_rad_s,
            max_sample_age_s=feedback.max_sample_age_s)
        return XArmRuntimeCore(
            executor, planner, read_state, clear_view, feedback)
    except BaseException:
        if callable(getattr(executor, "shutdown", None)):
            executor.shutdown()
        raise
