"""AutoDex FR3 force-stop stroke and immediate reverse-path withdrawal.

The 20 mm axial path is planned elsewhere. This adapter uses the stock
Franka follower with a 12 N *incremental* force stop along the measured
socket axis and the configured held speed cap. The pre-insertion wrench is
the reference, so carried load and sensor bias are not mistaken for contact.
It never labels physical key depth or visual task success.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .franka_completion_checked import is_demo_completion_checked_executor
from .end_effector import end_effector_spec


STOCK_PLACE_FORCE_N = 12.0


def reverse_executed_path(axial_arm: np.ndarray, measured_arm: np.ndarray,
                          *, max_path_error_rad: float = .05) -> np.ndarray:
    """Join measured contact position to the saved stroke, then ascend it."""
    path = np.asarray(axial_arm, dtype=np.float64)
    measured = np.asarray(measured_arm, dtype=np.float64)
    if (path.ndim != 2 or path.shape[1] != 7 or len(path) < 2 or
            measured.shape != (7,) or not np.isfinite(path).all() or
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

    def follow_stock_force_insertion(self, axial: np.ndarray, *,
                                     baseline_force_robot_n: np.ndarray,
                                     force_axis_robot: np.ndarray,
                                     force_threshold_n: float = STOCK_PLACE_FORCE_N) -> dict:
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
        axis = axis / axis_norm
        started = time.time()
        # Deliberately omit speed: stock traj_speed and the executor's
        # configured held-object cap apply. The follower stops on contact.
        self.executor._follow(path[:, :7],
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
            retreat = reverse_executed_path(
                path[:, :7], np.asarray(contact_state.get("qpos")))
            # Reverse the already checked axis stroke immediately, while the
            # key remains gripped. A reflex/error or failed ascent propagates.
            self.executor._follow(retreat, abort_on_contact=True)
        return {
            "schema": "precision_insertion_stock_force_result_v1",
            "started_at_s": started, "completed_at_s": time.time(),
            "safety_abort": contact,
            "retreat_completed": contact and retreat is not None,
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

    def follow_contact_start(self, axial: np.ndarray, *,
                             baseline_force_robot_n: np.ndarray,
                             force_axis_robot: np.ndarray,
                             force_threshold_n: float = STOCK_PLACE_FORCE_N) -> dict:
        """Follow the audited axial path until first contact, then hold.

        Unlike :meth:`follow_stock_force_insertion`, this method never
        withdraws.  It is exclusively the controller boundary used before a
        contact-start policy.  Reaching the end of the path without a force
        event is *not* accepted as contact and must not start the policy.
        """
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
            raise ValueError("contact start needs a finite full-joint axial path")
        axis = axis / axis_norm
        started = time.time()
        self.executor._follow(
            path[:, :7],
            stop_wrench_delta_axis_n=force_threshold_n,
            stop_wrench_reference_force=baseline,
            stop_wrench_axis=axis,
            abort_on_contact=True)
        contact = bool(self.executor._last_stop_on_contact)
        terminal = self.executor.arm.get_data()
        if not isinstance(terminal, dict):
            raise RuntimeError("contact-start motion lacks terminal FR3 feedback")
        wrench = np.asarray(terminal.get("wrench"), dtype=np.float64)
        qpos = np.asarray(terminal.get("qpos"), dtype=np.float64)
        if (wrench.shape != (6,) or qpos.shape != (7,) or
                not np.isfinite(wrench).all() or not np.isfinite(qpos).all()):
            raise RuntimeError("contact-start terminal FR3 feedback is malformed")
        return {
            "schema": "precision_insertion_contact_start_motion_v1",
            "started_at_s": started,
            "completed_at_s": time.time(),
            "contact_detected": contact,
            "retreat_commanded": False,
            "force_threshold_n": force_threshold_n,
            "force_metric": "increment_from_preinsert_along_socket_axis",
            "baseline_force_robot_n": baseline.tolist(),
            "force_axis_robot": axis.tolist(),
            "contact_force_increment_axis_n": float(np.dot(
                wrench[:3] - baseline, axis)),
            "terminal_wrench": wrench.tolist(),
            "terminal_arm_q": qpos.tolist(),
            "terminal_hold_acknowledged": True,
            "speed_source": "stock_franka_traj_speed",
        }
