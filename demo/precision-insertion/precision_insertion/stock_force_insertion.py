"""AutoDex FR3 force-stop stroke with an explicit contact response.

The 20 mm axial path is planned elsewhere. This adapter uses the stock
Franka follower with a 12 N *incremental* force stop along the measured
socket axis and the configured held speed cap. The pre-insertion wrench is
the reference, so carried load and sensor bias are not mistaken for contact.
Verification runs reverse the visited stroke after a force stop. Repeated
task experiments may instead keep the stopped pose so the separate release
callback can open the gripper and let the key settle. It never labels physical
key depth or visual task success.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .franka_completion_checked import is_demo_completion_checked_executor
from .end_effector import end_effector_spec


STOCK_PLACE_FORCE_N = 12.0
FORCE_LIMIT_ACTIONS = frozenset({"retreat", "release_and_continue"})


def validate_force_limit_action(value: str) -> str:
    if value not in FORCE_LIMIT_ACTIONS:
        raise ValueError(
            "force limit action must be retreat or release_and_continue")
    return value


def reverse_executed_path(axial_arm: np.ndarray, measured_arm: np.ndarray,
                          *, max_path_error_rad: float = .05) -> np.ndarray:
    """Join measured contact position to the saved stroke, then ascend it."""
    path = np.asarray(axial_arm, dtype=np.float64)
    measured = np.asarray(measured_arm, dtype=np.float64)
    if (path.ndim != 2 or path.shape[1] not in (6, 7) or len(path) < 2 or
            measured.shape != (path.shape[1],) or not np.isfinite(path).all() or
            not np.isfinite(measured).all() or
            not math.isfinite(max_path_error_rad) or max_path_error_rad <= 0):
        raise ValueError("reverse insertion needs finite saved and measured joints")
    segment = path[1:] - path[:-1]
    denom = np.sum(segment * segment, axis=1)
    fraction = np.divide(
        np.sum((measured - path[:-1]) * segment, axis=1), denom,
        out=np.zeros(len(segment)), where=denom > 0)
    fraction = np.clip(fraction, 0.0, 1.0)
    projections = path[:-1] + fraction[:, None] * segment
    errors = np.linalg.norm(projections - measured, axis=1)
    index = int(np.argmin(errors))
    if errors[index] > max_path_error_rad:
        raise RuntimeError("contact stop is off the planned axial path")
    # The first command starts at measured feedback. No endpoint landing or
    # full-stroke reversal can jump to an unvisited joint waypoint.
    return np.vstack((measured, projections[index], path[index::-1]))


class FrankaForceStopInsertionAdapter:
    """Reuse the session's completion-checked stock follower and speed profile."""

    def __init__(self, executor):
        if not is_demo_completion_checked_executor(executor):
            raise TypeError("force-stop insertion needs the session FR3 executor")
        self.executor = executor

    def stop_and_acknowledge(self) -> dict:
        return self.executor.stop_and_acknowledge()

    def follow_stock_force_segment(
        self, axial: np.ndarray, *, baseline_force_robot_n: np.ndarray,
        force_axis_robot: np.ndarray,
        force_threshold_n: float = STOCK_PLACE_FORCE_N,
    ) -> dict:
        """Execute one stopped axial segment and hold if force is reached."""
        return self.follow_stock_force_insertion(
            axial, baseline_force_robot_n=baseline_force_robot_n,
            force_axis_robot=force_axis_robot,
            force_threshold_n=force_threshold_n,
            force_limit_action="release_and_continue")

    def retreat_stock_force_path(self, visited: np.ndarray) -> dict:
        """Return from the measured stopped point over the path already visited."""
        path = np.asarray(visited, dtype=np.float64)
        spec = end_effector_spec(getattr(self.executor, "hand_name", "inspire"))
        if (path.ndim != 2 or path.shape[1] != spec.full_dof or len(path) < 2 or
                not np.isfinite(path).all()):
            raise ValueError("moving-socket retreat needs a finite visited path")
        state = self.executor.arm.get_data()
        if not isinstance(state, dict):
            raise RuntimeError("moving-socket retreat lacks FR3 feedback")
        reverse = reverse_executed_path(
            path[:, :spec.arm_dof], np.asarray(state.get("qpos"), dtype=np.float64))
        self.executor._follow(reverse, abort_on_contact=True)
        return {
            "schema": "precision_insertion_moving_socket_retreat_v1",
            "visited_sample_count": len(path),
            "reverse_sample_count": len(reverse),
            "terminal_hold_acknowledged": True,
            "terminal_arm_q": path[0, :spec.arm_dof].tolist(),
        }

    def follow_stock_force_insertion(self, axial: np.ndarray, *,
                                     baseline_force_robot_n: np.ndarray,
                                     force_axis_robot: np.ndarray,
                                     force_threshold_n: float = STOCK_PLACE_FORCE_N,
                                     force_limit_action: str = "retreat") -> dict:
        path = np.asarray(axial, dtype=np.float64)
        spec = end_effector_spec(getattr(self.executor, "hand_name", "inspire"))
        baseline = np.asarray(baseline_force_robot_n, dtype=np.float64)
        axis = np.asarray(force_axis_robot, dtype=np.float64)
        axis_norm = float(np.linalg.norm(axis))
        if (path.ndim != 2 or path.shape[1] != spec.full_dof or len(path) < 2 or
                not np.isfinite(path).all() or
                baseline.shape != (3,) or not np.isfinite(baseline).all() or
                axis.shape != (3,) or not np.isfinite(axis).all() or
                axis_norm <= 0 or
                not math.isfinite(force_threshold_n) or force_threshold_n <= 0):
            raise ValueError("stock insertion needs a finite full-joint axial path")
        action = validate_force_limit_action(force_limit_action)
        axis = axis / axis_norm
        started = time.time()
        # Deliberately omit speed: stock traj_speed and the executor's
        # configured held-object cap apply. The follower stops on contact.
        self.executor._follow(path[:, :spec.arm_dof],
                              stop_wrench_delta_axis_n=force_threshold_n,
                              stop_wrench_reference_force=baseline,
                              stop_wrench_axis=axis,
                              abort_on_contact=True)
        contact = bool(self.executor._last_stop_on_contact)
        # The required completion-checked _follow already stops the velocity
        # stream and acknowledges stationary feedback, including force stops.
        # A second stop here would delay the reverse ascent after contact.
        retreat = None
        contact_state = None
        if contact:
            contact_state = self.executor.arm.get_data()
            if not isinstance(contact_state, dict):
                raise RuntimeError("contact stop lacks FR3 feedback")
            if action == "retreat":
                retreat = reverse_executed_path(
                    path[:, :spec.arm_dof], np.asarray(contact_state.get("qpos")))
                # Reverse the already checked axis stroke immediately, while
                # the key remains gripped. A reflex/error or failed ascent
                # propagates. Repeated experiments deliberately skip this
                # branch and hand the stationary contact pose to release.
                self.executor._follow(retreat, abort_on_contact=True)
        contact_handling = (
            "stroke_completed_without_force_limit" if not contact else
            "retreated_to_preinsert" if action == "retreat" else
            "held_at_contact_for_release")
        terminal_arm_q = (
            path[0, :spec.arm_dof] if contact and action == "retreat" else
            np.asarray(contact_state["qpos"], dtype=np.float64)
            if contact else path[-1, :spec.arm_dof])
        return {
            "schema": "precision_insertion_stock_force_result_v1",
            "started_at_s": started, "completed_at_s": time.time(),
            "safety_abort": contact,
            "retreat_completed": contact and retreat is not None,
            "force_limit_exceeded": contact,
            "force_limit_action": action,
            "contact_handling": contact_handling,
            "terminal_arm_q": terminal_arm_q.tolist(),
            "force_threshold_n": force_threshold_n,
            "force_metric": "increment_from_preinsert_along_socket_axis",
            "baseline_force_robot_n": baseline.tolist(),
            "force_axis_robot": axis.tolist(),
            "contact_force_increment_axis_n": (
                None if contact_state is None else float(np.dot(
                    np.asarray(contact_state["wrench"], dtype=np.float64)[:3]
                    - baseline, axis))),
            "contact_wrench": (None if contact_state is None else
                               np.asarray(contact_state["wrench"],
                                          dtype=np.float64).tolist()),
            "terminal_hold_acknowledged": True,
            "speed_source": "stock_franka_traj_speed",
        }
