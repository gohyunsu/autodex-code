"""Demo-local completion check around the AutoDex-derived FR3 follower.

The precision checkout's AutoDex-derived follower raises on a stalled or
timed-out stream and checks the daemon's stream-stop response before its
terminal hand ramp or endpoint move. This subclass waits for stationary
feedback without sending that stop command a second time, then checks measured
joint completion before allowing its deferred final hand ramp.  The precision
runtime does not switch from the velocity stream to a blocking position move
at a segment endpoint: that mode transition caused the FR3 to report velocity
and acceleration discontinuities after an otherwise completed clear-view
return.  The same measured 0.04 rad endpoint contract is used for every
segment instead.

This is *not* a robot-side watchdog or a force servo. The installed ParaDex
daemon has its own command-expiry watchdog; this mixin checks completion and
acknowledges a stopped stream through that daemon. It does not claim that a
key physically reached the socket depth.
"""

from __future__ import annotations

import math
import re
import time
from functools import lru_cache

import numpy as np

_COMPOSED_TYPE = None
STOCK_COMPLETION_TOLERANCE_RAD = 0.04


class CompletionCheckedFrankaMixin:
    """Preserve stock path following but fail closed at its terminal boundary.

    The stock class is imported only when the FR3 runtime opens, after its
    planner initializes CUDA. Importing this module for CPU-only tests or
    static configuration does not initialize cuRobo or connect to hardware.
    """

    # Match the stock follower's L2 endpoint tolerance for streamed paths.
    completion_max_path_error_rad = STOCK_COMPLETION_TOLERANCE_RAD
    # A new libfranka velocity control loop starts from a zero command.  The
    # previous 0.05 rad/s acknowledgement allowed the next segment to start
    # while the arm was still visibly moving, which produced a command
    # discontinuity at exactly the pickup -> held-withdrawal boundary.  This
    # is a segment-handoff condition, not a new task-success rejection rule.
    stop_max_joint_velocity_rad_s = 0.005
    stop_wait_s = 1.0

    def _follow(
        self, arm_traj, hand_traj=None, speed=None,
        abort_on_contact=False, stop_wrench_z=None,
        stop_wrench_delta_axis_n=None,
        stop_wrench_reference_force=None, stop_wrench_axis=None,
        slowdown_wrist_target=None, slowdown_wrist_references=None,
        proximity_hand_traj=None,
    ):
        path = np.atleast_2d(np.asarray(arm_traj, dtype=np.float64))
        arm_dof = int(getattr(self, "arm_dof", path.shape[1]))
        if (path.ndim != 2 or arm_dof not in (6, 7) or
                path.shape[1] != arm_dof or len(path) == 0 or
                not np.all(np.isfinite(path))):
            raise ValueError("completion-checked robot path needs six or seven finite arm joints")
        if getattr(self, "_precision_follow_active", False):
            raise RuntimeError("concurrent FR3 follow is not supported")
        original_land_tol = self.land_tol
        original_follow_tol = self.follow_tol
        had_own_ramp = "_ramp_hand" in self.__dict__
        original_ramp = self._ramp_hand
        saved_own_ramp = self.__dict__.get("_ramp_hand")
        deferred = []

        def defer_ramp(target):
            deferred.append(np.asarray(target, dtype=np.float64).copy())

        self._precision_follow_active = True
        # Never switch control modes merely to reduce an already accepted
        # streamed endpoint residual.  In the 2026-11-30 extraction the stock
        # landing started a new position generator after the clear-view stream
        # and triggered a reflex.  Measured completion below is authoritative.
        self.land_tol = math.inf
        # Use the stock L2 convergence tolerance for the streaming segment.
        self.follow_tol = min(original_follow_tol,
                              self.completion_max_path_error_rad)
        self._ramp_hand = defer_ramp
        terminal_reference_stall = False
        self._precision_transfer_tail = None
        try:
            try:
                result = super()._follow(
                    path, hand_traj, speed=speed,
                    abort_on_contact=(abort_on_contact or
                                      bool(getattr(self, "_holding_object", False))),
                    stop_wrench_z=stop_wrench_z,
                    stop_wrench_delta_axis_n=stop_wrench_delta_axis_n,
                    stop_wrench_reference_force=stop_wrench_reference_force,
                    stop_wrench_axis=stop_wrench_axis,
                    slowdown_wrist_target=slowdown_wrist_target,
                    slowdown_wrist_references=slowdown_wrist_references,
                    proximity_hand_traj=proximity_hand_traj)
            except RuntimeError as exc:
                # A transfer may reach its final time reference while the FR3
                # still has a small joint residual. The following camera and
                # operator checkpoint judges whether the held key is over the
                # socket; an exact joint endpoint is not the task outcome.
                # Stock has already stopped the stream before this exception.
                match = re.fullmatch(
                    r"FR3 stream incomplete \(stalled reference\) at waypoint (\d+)/(\d+)",
                    str(exc))
                if (match is None or int(match.group(1)) != len(path) - 1 or
                        int(match.group(2)) != len(path)):
                    raise
                terminal_reference_stall = True
                result = None
        finally:
            self.land_tol = original_land_tol
            self.follow_tol = original_follow_tol
            if had_own_ramp:
                self._ramp_hand = saved_own_ramp
            else:
                del self._ramp_hand
            self._precision_follow_active = False

        # The follower already sent stop_streaming and checked its response.
        # Wait for measured rest without another daemon command.
        stop, state = self._await_stationary()
        if stop.get("acknowledged") is not True:
            raise RuntimeError("FR3 stream stop was not acknowledged")
        # A deliberate force-stop is *not* endpoint completion. Its caller
        # receives the stock contact flag and must handle the partial stroke.
        if ((stop_wrench_z is not None or
             stop_wrench_delta_axis_n is not None) and
                self._last_stop_on_contact):
            return result
        if (not isinstance(state, dict) or
                np.asarray(state.get("qpos", [])).shape != (arm_dof,) or
                np.asarray(state.get("qvel", [])).shape != (arm_dof,)):
            raise RuntimeError("FR3 has no terminal joint feedback")
        measured = np.asarray(state["qpos"], dtype=np.float64)
        velocity = np.asarray(state["qvel"], dtype=np.float64)
        if not np.all(np.isfinite(measured)) or not np.all(np.isfinite(velocity)):
            raise RuntimeError("FR3 terminal joint feedback is not finite")
        endpoint_error = float(np.linalg.norm(measured - path[-1, :arm_dof]))
        max_velocity = float(np.max(np.abs(velocity)))
        arm_error = bool(self.arm.is_error())
        if (terminal_reference_stall and
                getattr(self, "_precision_held_stage", None) == "transfer"):
            if arm_error:
                raise RuntimeError("FR3 transfer stopped with arm error")
            self._precision_transfer_tail = {
                "completion_mode": "final_reference_stalled_visual_checkpoint",
                "terminal_joint_error_l2_rad": endpoint_error,
                "terminal_goal_reached": False,
            }
            return result
        if arm_error or endpoint_error > self.completion_max_path_error_rad:
            raise RuntimeError(
                "FR3 stream did not finish at a measured stationary endpoint "
                f"(joint_error_l2_rad={endpoint_error:.6f}, "
                f"limit_l2_rad={self.completion_max_path_error_rad:.6f}, "
                f"max_joint_velocity_rad_s={max_velocity:.6f}, "
                f"velocity_limit_rad_s={self.stop_max_joint_velocity_rad_s:.6f}, "
                f"arm_error={arm_error})")
        # The stock executor deliberately does not servo a parallel gripper
        # along the arm trajectory.  It keeps the jaws open during approach
        # and closes them in the following grasp stage, so no deferred ramp is
        # expected here.  Inspire still requires exactly one terminal ramp.
        if hand_traj is not None and not bool(getattr(
                self, "_is_parallel_gripper", False)):
            if len(deferred) != 1:
                raise RuntimeError("stock follower did not defer one final hand ramp")
            original_ramp(deferred[0])
        elif deferred:
            raise RuntimeError("stock follower unexpectedly ramped the hand")
        return result

    def stop_and_acknowledge(self) -> dict:
        """Stop the stream and acknowledge only a measured stationary arm."""
        response = self.arm.stop_streaming()
        if not isinstance(response, dict) or response.get("type") != "success":
            return {"acknowledged": False, "reason": "stream_stop_not_accepted"}
        stop, _state = self._await_stationary()
        return stop

    def _await_stationary(self) -> tuple[dict, dict | None]:
        """Return the stationary acknowledgement and its measured state."""
        deadline = time.monotonic() + self.stop_wait_s
        while True:
            state = self.arm.get_data()
            velocity = (None if not isinstance(state, dict) else
                        np.asarray(state.get("qvel", []), dtype=np.float64))
            if (velocity is not None and velocity.shape == (7,) and
                    np.all(np.isfinite(velocity)) and
                    np.max(np.abs(velocity)) <=
                    self.stop_max_joint_velocity_rad_s):
                return ({"acknowledged": True,
                         "max_joint_velocity_rad_s":
                         float(np.max(np.abs(velocity)))}, state)
            if time.monotonic() >= deadline:
                return ({"acknowledged": False,
                         "reason": "stationary_feedback_not_observed"}, None)
            time.sleep(0.01)


@lru_cache(maxsize=1)
def completion_checked_franka_class():
    """Construct the demo subclass only after planner/CUDA initialization."""
    global _COMPOSED_TYPE
    from src.execution.franka_executor import FrankaExecutor

    class CompletionCheckedFrankaExecutor(
            CompletionCheckedFrankaMixin, FrankaExecutor):
        pass

    _COMPOSED_TYPE = CompletionCheckedFrankaExecutor
    return CompletionCheckedFrankaExecutor


def is_demo_completion_checked_executor(executor) -> bool:
    """Recognize a commissioned precision executor without importing cuRobo.

    The historical FR3 path uses the exact completion-checked subclass. The
    xArm path uses AutoDex's generic RealExecutor, whose blocking trajectory
    follower already checks its measured terminal state.
    """
    if _COMPOSED_TYPE is not None and type(executor) is _COMPOSED_TYPE:
        return True
    kind = type(executor)
    return (kind.__module__ == "autodex.executor.real" and
            kind.__name__ == "RealExecutor" and
            getattr(executor, "arm_dof", None) == 6 and
            getattr(executor, "arm_name", None) == "xarm" and
            getattr(executor, "hand_name", None) == "robotiq_2f85")
