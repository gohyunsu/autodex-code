"""First-party xArm6 + Robotiq adapters for precision insertion.

Planning, checkpointing and outcome labels remain owned by the shared task
pipeline.  These adapters map saved trajectories onto the existing AutoDex
xArm executor and reuse its learned-torque contact monitor.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
from uuid import uuid4

import numpy as np

from autodex.executor.real import (
    ContactDetected,
    XARM_PLACE_CONTACT_STARTUP_BLANK_S,
    XARM_PLACE_CONTACT_SUSTAINED_TICKS,
    XARM_PLACE_CONTACT_THRESHOLD_NM,
)
from .franka_measured_lift import MeasuredLiftMonitorLimits
from .live_robot_state import LiveRobotState
from .stock_force_insertion import (
    validate_force_limit_action, reverse_executed_path,
)


def _write_new(path: Path, record: dict) -> str:
    payload = (json.dumps(
        record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(payload)
    return hashlib.sha256(payload).hexdigest()


def _validate_executor(executor) -> None:
    if (getattr(executor, "arm_dof", None) != 6 or
            getattr(executor, "hand_name", None) != "robotiq_2f85" or
            not callable(getattr(executor, "follow_joint_trajectory", None)) or
            not callable(getattr(getattr(executor, "arm", None), "hold", None))):
        raise TypeError("xArm adapters require the session xArm6/Robotiq executor")


class XArmMeasuredMotionAdapter:
    """Execute lift/transfer paths and save measured xArm/Robotiq traces."""

    def __init__(self, *, executor, read_state, trace_root: Path,
                 limits: MeasuredLiftMonitorLimits) -> None:
        _validate_executor(executor)
        if not callable(read_state):
            raise TypeError("xArm measured motion needs a live state reader")
        if not isinstance(limits, MeasuredLiftMonitorLimits):
            raise TypeError("xArm measured motion needs explicit limits")
        limits.validate()
        self.executor = executor
        self.read_state = read_state
        self.trace_root = Path(trace_root).expanduser().resolve()
        self.limits = limits
        self._active = False

    def stop_and_acknowledge(self) -> dict:
        self.executor.arm.hold()
        q = np.asarray(self.executor.arm.get_data()["qpos"], dtype=np.float64)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise RuntimeError("xArm hold lacks measured joints")
        return {"acknowledged": True, "arm_q": q.tolist(),
                "source": "xarm_measured_hold"}

    def follow_lift(self, trajectory, *, max_duration_s: float,
                    expected_hand_raw, trajectory_sha256: str) -> dict:
        trace_path, started, completed, _, digest = self._follow(
            "lift", trajectory, max_duration_s, expected_hand_raw,
            trajectory_sha256)
        return {
            "schema": "precision_insertion_external_lift_result_v1",
            "trajectory_complete": True, "force_abort": False,
            "terminal_hold_acknowledged": True,
            "trajectory_sha256": trajectory_sha256,
            "started_at_s": started, "completed_at_s": completed,
            "controller_trace_path": str(trace_path),
            "controller_trace_sha256": digest,
        }

    def follow_transfer(self, trajectory, *, max_duration_s: float,
                        expected_hand_raw, trajectory_sha256: str) -> dict:
        return self._follow_held(
            "transfer", trajectory, max_duration_s, expected_hand_raw,
            trajectory_sha256)

    def follow_lateral(self, trajectory, *, max_duration_s: float,
                       expected_hand_raw, trajectory_sha256: str) -> dict:
        return self._follow_held(
            "lateral", trajectory, max_duration_s, expected_hand_raw,
            trajectory_sha256)

    def _follow_held(self, stage, trajectory, max_duration_s,
                     expected_hand_raw, trajectory_sha256) -> dict:
        trace_path, started, completed, trace, _ = self._follow(
            stage, trajectory, max_duration_s, expected_hand_raw,
            trajectory_sha256)
        shared = {
            "schema": "precision_insertion_xarm_held_motion_source_v1",
            "stage": stage, "trajectory_sha256": trajectory_sha256,
            "started_at_s": started, "completed_at_s": completed,
            "controller_trace_path": str(trace_path),
        }
        fields = {
            "trajectory_feedback": ("sample_timestamp_s", "arm_q", "arm_qvel"),
            "safety": ("sample_timestamp_s", "wrench",
                       "force_norm_n", "torque_norm_nm"),
            "grasp_state": ("sample_timestamp_s", "hand_timestamp_s",
                            "hand_raw_measured", "hand_raw_commanded",
                            "hand_tracking_error_raw"),
        }
        sources = {}
        for name, keys in fields.items():
            path = trace_path.parent / f"{name}.json"
            record = {**shared, "source": name,
                      "samples": [{key: row[key] for key in keys}
                                  for row in trace["samples"]]}
            if name == "grasp_state":
                record["grasp_held_scope"] = (
                    "measured_robotiq_hold_only_not_key_presence")
                record["expected_hand_raw"] = np.asarray(
                    expected_hand_raw, dtype=np.float64).tolist()
            sources[name] = {"path": str(path),
                             "sha256": _write_new(path, record)}
        return {
            "schema": f"precision_insertion_external_{stage}_result_v1",
            "trajectory_complete": True, "safety_abort": False,
            "grasp_held": True,
            "grasp_held_scope": "measured_robotiq_hold_only_not_key_presence",
            "terminal_hold_acknowledged": True,
            "trajectory_sha256": trajectory_sha256,
            "started_at_s": started, "completed_at_s": completed,
            "source_records": sources,
        }

    def _follow(self, stage, trajectory, max_duration_s,
                expected_hand_raw, trajectory_sha256):
        if stage not in {"lift", "transfer", "lateral"}:
            raise ValueError("unknown xArm held-motion stage")
        path = np.asarray(trajectory, dtype=np.float64)
        expected = np.asarray(expected_hand_raw, dtype=np.float64)
        if (path.ndim != 2 or path.shape[1] != 7 or len(path) < 2 or
                not np.isfinite(path).all() or expected.shape != (1,) or
                not np.isfinite(expected).all() or
                not np.allclose(path[:, 6:], path[0, 6:],
                                atol=1e-8, rtol=0) or
                not isinstance(trajectory_sha256, str) or
                len(trajectory_sha256) != 64 or
                type(max_duration_s) not in (int, float) or
                not math.isfinite(max_duration_s) or max_duration_s <= 0 or
                self._active):
            raise ValueError("xArm held motion needs one finite saved path")
        self.trace_root.mkdir(parents=True, exist_ok=True)
        trace_dir = self.trace_root / f"{stage}_{uuid4().hex}"
        trace_dir.mkdir(exist_ok=False)
        stop = threading.Event()
        samples, sample_error = [], []

        def sample_loop():
            period = min(0.02, self.limits.max_state_gap_s / 4.0)
            while not stop.is_set():
                try:
                    state = self.read_state()
                    if not isinstance(state, LiveRobotState):
                        raise RuntimeError("xArm state reader returned no state")
                    samples.append({
                        "sample_timestamp_s": state.sample_timestamp_s,
                        "hand_timestamp_s": state.hand_timestamp_s,
                        "arm_q": state.full_q[:6].tolist(),
                        "arm_qvel": state.arm_qvel.tolist(),
                        "wrench": state.wrench.tolist(),
                        "force_norm_n": float(np.linalg.norm(state.wrench[:3])),
                        "torque_norm_nm": float(np.linalg.norm(state.wrench[3:])),
                        "hand_raw_measured": state.hand_raw_measured.tolist(),
                        "hand_raw_commanded": state.hand_raw_commanded.tolist(),
                        "hand_tracking_error_raw":
                            state.max_hand_command_error_raw,
                    })
                except BaseException as exc:
                    sample_error.append(exc)
                    return
                stop.wait(period)

        started = time.time()
        worker = threading.Thread(
            target=sample_loop, name=f"xarm-{stage}-feedback", daemon=True)
        self._active = True
        worker.start()
        failure, stop_ack = None, None
        try:
            self.executor.follow_joint_trajectory(path)
            stop_ack = self.stop_and_acknowledge()
        except BaseException as exc:
            failure = exc
            try:
                stop_ack = self.stop_and_acknowledge()
            except BaseException as stop_exc:
                stop_ack = {"acknowledged": False, "error": str(stop_exc)}
        finally:
            stop.set()
            worker.join(timeout=self.limits.max_state_gap_s)
            self._active = False
        completed = time.time()
        if failure is None and sample_error:
            failure = sample_error[0]
        if failure is None and (
                len(samples) < self.limits.minimum_samples or
                completed - started > max_duration_s):
            failure = RuntimeError(
                f"xArm {stage} lacks measured samples or timed out")
        trace = {
            "schema": f"precision_insertion_xarm_measured_{stage}_trace_v1",
            "trajectory_sha256": trajectory_sha256,
            "started_at_s": started, "completed_at_s": completed,
            "status": "completed" if failure is None else "aborted",
            "limits": vars(self.limits), "samples": samples,
            "stop_acknowledgement": stop_ack,
            "error": None if failure is None else {
                "type": type(failure).__name__, "message": str(failure)},
        }
        trace_path = trace_dir / "controller_trace.json"
        digest = _write_new(trace_path, trace)
        if failure is not None:
            raise RuntimeError(
                f"xArm {stage} aborted; trace: {trace_path}") from failure
        return trace_path, started, completed, trace, digest


class XArmForceStopInsertionAdapter:
    """Run the saved socket-axis path with the existing torque monitor."""

    def __init__(self, executor) -> None:
        _validate_executor(executor)
        self.executor = executor

    def stop_and_acknowledge(self) -> dict:
        self.executor.arm.hold()
        q = np.asarray(self.executor.arm.get_data()["qpos"], dtype=np.float64)
        return {"acknowledged": True, "arm_q": q.tolist(),
                "source": "xarm_measured_hold"}

    def _monitor(self):
        return self.executor._make_monitor(
            thresh_nm=XARM_PLACE_CONTACT_THRESHOLD_NM,
            model_path=os.environ.get("PRECISION_XARM_TAU_MODEL"),
            watch_joints=(1, 2),
            sustained_ticks=XARM_PLACE_CONTACT_SUSTAINED_TICKS,
            startup_blank_s=XARM_PLACE_CONTACT_STARTUP_BLANK_S)

    def follow_stock_force_segment(
        self, axial: np.ndarray, *, baseline_force_robot_n: np.ndarray,
        force_axis_robot: np.ndarray, force_threshold_n: float = 12.0,
    ) -> dict:
        return self.follow_stock_force_insertion(
            axial, baseline_force_robot_n=baseline_force_robot_n,
            force_axis_robot=force_axis_robot,
            force_threshold_n=force_threshold_n,
            force_limit_action="release_and_continue")

    def retreat_stock_force_path(self, visited: np.ndarray) -> dict:
        path = np.asarray(visited, dtype=np.float64)
        if path.ndim != 2 or path.shape[1] != 7 or len(path) < 2:
            raise ValueError("xArm retreat needs one saved full-joint path")
        measured = np.asarray(
            self.executor.arm.get_data()["qpos"], dtype=np.float64)
        reverse = reverse_executed_path(path[:, :6], measured)
        self.executor._move_joints(reverse)
        self.stop_and_acknowledge()
        return {
            "schema": "precision_insertion_moving_socket_retreat_v1",
            "visited_sample_count": len(path),
            "reverse_sample_count": len(reverse),
            "terminal_hold_acknowledged": True,
        }

    def follow_stock_force_insertion(
        self, axial: np.ndarray, *, baseline_force_robot_n: np.ndarray,
        force_axis_robot: np.ndarray, force_threshold_n: float = 12.0,
        force_limit_action: str = "retreat",
    ) -> dict:
        path = np.asarray(axial, dtype=np.float64)
        action = validate_force_limit_action(force_limit_action)
        if (path.ndim != 2 or path.shape[1] != 7 or len(path) < 2 or
                not np.isfinite(path).all()):
            raise ValueError("xArm insertion needs one finite full-joint path")
        started = time.time()
        monitor = self._monitor()
        monitor.warmup(seconds=1.0)
        contact = False
        try:
            self.executor._move_joints(
                path[:, :6], None, monitor=monitor,
                proximity_hand_traj=path[:, 6:])
        except ContactDetected:
            contact = True
            self.executor.arm.hold()
        measured = np.asarray(
            self.executor.arm.get_data()["qpos"], dtype=np.float64)
        retreat = None
        if contact and action == "retreat":
            retreat = reverse_executed_path(path[:, :6], measured)
            self.executor._move_joints(retreat)
            measured = np.asarray(
                self.executor.arm.get_data()["qpos"], dtype=np.float64)
        self.stop_and_acknowledge()
        return {
            "schema": "precision_insertion_stock_force_result_v1",
            "started_at_s": started, "completed_at_s": time.time(),
            "safety_abort": contact,
            "retreat_completed": contact and retreat is not None,
            "force_limit_exceeded": contact,
            "force_limit_action": action,
            "contact_handling": (
                "stroke_completed_without_force_limit" if not contact else
                "retreated_to_preinsert" if action == "retreat" else
                "held_at_contact_for_release"),
            "terminal_arm_q": measured.tolist(),
            "force_threshold_n": XARM_PLACE_CONTACT_THRESHOLD_NM,
            "force_metric": "xarm_learned_torque_residual_nm",
            "baseline_force_robot_n": np.asarray(
                baseline_force_robot_n, dtype=np.float64).tolist(),
            "force_axis_robot": np.asarray(
                force_axis_robot, dtype=np.float64).tolist(),
            "contact_force_increment_axis_n": None,
            "contact_wrench": None,
            "contact_torque_residual_nm": (
                monitor.last_dev.tolist() if contact else None),
            "terminal_hold_acknowledged": True,
            "speed_source": "autodex_xarm_held_speed_profile",
        }
