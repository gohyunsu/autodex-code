"""Segmented guarded descent that re-corrects when the tracked socket moves."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from .geometry import validate_se3
from .mvgotrack import socket_motion_exceeds_alignment
from .stock_force_insertion import validate_force_limit_action


@dataclass(frozen=True)
class MovingSocketDescentPlan:
    axial: np.ndarray
    socket_pose_robot: np.ndarray
    waypoint_count: int
    source: str

    def validated(self) -> "MovingSocketDescentPlan":
        axial = np.asarray(self.axial, dtype=float)
        if (axial.ndim != 2 or len(axial) < 2 or
                not np.all(np.isfinite(axial)) or
                type(self.waypoint_count) is not int or
                self.waypoint_count < 1 or not isinstance(self.source, str) or
                not self.source):
            raise ValueError("moving-socket descent plan is incomplete")
        return MovingSocketDescentPlan(
            axial=axial, socket_pose_robot=validate_se3(
                self.socket_pose_robot, name="descent T_robot_socket"),
            waypoint_count=self.waypoint_count, source=self.source)


def _segments(path: np.ndarray, waypoint_count: int) -> list[np.ndarray]:
    count = min(max(1, waypoint_count), len(path) - 1)
    boundaries = np.linspace(0, len(path) - 1, count + 1)
    boundaries = np.unique(np.rint(boundaries).astype(int))
    return [path[first:last + 1] for first, last in
            zip(boundaries[:-1], boundaries[1:]) if last > first]


class MovingSocketDescentController:
    """Execute, observe, retreat and replan until one target remains stable.

    The movement decision reuses the task's configured XY and axis alignment
    tolerances.  There is deliberately no separate retry count or tighter
    moving-target threshold.
    """

    def __init__(
        self, *, initial_plan: MovingSocketDescentPlan,
        observe_socket: Callable[[], np.ndarray],
        recorrect_and_replan: Callable[[], MovingSocketDescentPlan],
        baseline_force: Callable[[], np.ndarray],
        translation_tolerance_m: float, axis_tolerance_rad: float,
    ):
        if (not callable(observe_socket) or not callable(recorrect_and_replan) or
                not callable(baseline_force) or
                not math.isfinite(translation_tolerance_m) or
                translation_tolerance_m < 0 or
                not math.isfinite(axis_tolerance_rad) or
                axis_tolerance_rad < 0):
            raise ValueError("moving-socket descent callbacks/tolerances invalid")
        self.plan = initial_plan.validated()
        self.observe_socket = observe_socket
        self.recorrect_and_replan = recorrect_and_replan
        self.baseline_force = baseline_force
        self.translation_tolerance_m = translation_tolerance_m
        self.axis_tolerance_rad = axis_tolerance_rad

    def run(self, adapter, *, force_limit_action: str) -> dict:
        action = validate_force_limit_action(force_limit_action)
        begun = None
        events = []
        cycle = 0
        force_retry_count = 0
        force_limit_encountered = False
        while True:
            plan = self.plan.validated()
            reference = plan.socket_pose_robot
            baseline = np.asarray(self.baseline_force(), dtype=float)
            if baseline.shape != (3,) or not np.all(np.isfinite(baseline)):
                raise ValueError("moving-socket descent needs baseline force")
            visited = None
            restart = False
            for segment_index, segment in enumerate(
                    _segments(plan.axial, plan.waypoint_count)):
                result = adapter.follow_stock_force_segment(
                    segment, baseline_force_robot_n=baseline,
                    force_axis_robot=reference[:3, 2])
                begun = (float(result["started_at_s"]) if begun is None else begun)
                visited = (segment.copy() if visited is None else
                           np.concatenate((visited, segment[1:]), axis=0))
                if result["force_limit_exceeded"]:
                    force_limit_encountered = True
                    retreat = None
                    if action == "retreat":
                        retreat = adapter.retreat_stock_force_path(visited)
                    force_event = {
                        "cycle": cycle, "segment": segment_index,
                        "plan_source": plan.source,
                        "force_limit_exceeded": True,
                        "force_threshold_n": result.get("force_threshold_n"),
                        "contact_force_increment_axis_n": result.get(
                            "contact_force_increment_axis_n"),
                        "retreat": retreat,
                    }
                    if retreat is not None:
                        force_event["action"] = (
                            "retreat_recorrect_replan_after_force")
                        events.append(force_event)
                        self.plan = self.recorrect_and_replan().validated()
                        force_retry_count += 1
                        cycle += 1
                        restart = True
                        break
                    force_event["action"] = "hold_for_release_after_force"
                    events.append(force_event)
                    return {
                        **result,
                        "started_at_s": begun,
                        "completed_at_s": float(result["completed_at_s"]),
                        "retreat_completed": retreat is not None,
                        "force_limit_action": action,
                        "contact_handling": (
                            "retreated_to_preinsert" if retreat is not None else
                            "held_at_contact_for_release"),
                        "terminal_arm_q": (
                            retreat["terminal_arm_q"] if retreat is not None else
                            result["terminal_arm_q"]),
                        "moving_socket_cycles": events,
                        "moving_socket_cycle_count": cycle + 1,
                        "moving_socket_force_limit_encountered": True,
                        "moving_socket_force_retry_count": force_retry_count,
                        "moving_socket_final_handoff_path": plan.source,
                    }
                current = validate_se3(
                    self.observe_socket(), name="observed descent socket")
                moved, motion = socket_motion_exceeds_alignment(
                    reference, current,
                    translation_tolerance_m=self.translation_tolerance_m,
                    axis_tolerance_rad=self.axis_tolerance_rad)
                events.append({
                    "cycle": cycle, "segment": segment_index,
                    "plan_source": plan.source, "socket_motion": motion,
                })
                if moved:
                    confirmed = validate_se3(
                        self.observe_socket(),
                        name="confirmed observed descent socket")
                    confirmed_moved, confirmed_motion = (
                        socket_motion_exceeds_alignment(
                            reference, confirmed,
                            translation_tolerance_m=(
                                self.translation_tolerance_m),
                            axis_tolerance_rad=self.axis_tolerance_rad))
                    events[-1]["confirmation_socket_motion"] = (
                        confirmed_motion)
                    events[-1]["confirmed_moved"] = confirmed_moved
                    if not confirmed_moved:
                        events[-1]["action"] = "ignore_transient_tracker_motion"
                        continue
                    retreat = adapter.retreat_stock_force_path(visited)
                    events[-1]["retreat"] = retreat
                    events[-1]["action"] = "retreat_recorrect_replan"
                    self.plan = self.recorrect_and_replan().validated()
                    cycle += 1
                    restart = True
                    break
            if restart:
                continue
            # The final segment completed without a force stop and its socket
            # observation remained within the existing task tolerances.
            return {
                **result,
                "started_at_s": begun,
                "completed_at_s": float(result["completed_at_s"]),
                "safety_abort": False,
                "force_limit_exceeded": False,
                "retreat_completed": False,
                "force_limit_action": action,
                "contact_handling": "stroke_completed_without_force_limit",
                "moving_socket_cycles": events,
                "moving_socket_cycle_count": cycle + 1,
                "moving_socket_force_limit_encountered": (
                    force_limit_encountered),
                "moving_socket_force_retry_count": force_retry_count,
                "moving_socket_final_handoff_path": plan.source,
            }
