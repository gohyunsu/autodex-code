"""Execute a preplanned socket-axis release/clear-view path with stock FR3.

The plan is prepared before the insertion command. This callback opens the
hand after either a completed stroke or an explicitly requested repeated-run
force stop. A force-stop release retraces only the actually visited part of
the saved socket-axis path, then follows the same stock cuRobo retract.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .franka_completion_checked import is_demo_completion_checked_executor
from .end_effector import end_effector_spec
from .insertion_checkpoint import _metric_record
from .post_insertion_release import (
    SCHEMA as RELEASE_SCHEMA, verify_post_insertion_release,
)
from .socket_release import (
    plan_socket_release_exit, release_collision_scene,
    verify_socket_release_plan,
)
from .stock_force_insertion import reverse_executed_path
from .timing_profile import timed


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class _PreparedRelease:
    attempt_id: str
    report_path: Path
    report_sha256: str
    report: dict
    paths: dict[str, np.ndarray]
    revision: int


class StockSocketRelease:
    """One-use callback for the same FR3 executor and frozen camera session."""

    def __init__(self, *, executor, planner, read_state, path_limits,
                 successful_extraction=None):
        if not is_demo_completion_checked_executor(executor):
            raise TypeError("socket release needs the session's stock FR3 executor")
        if not callable(read_state):
            raise TypeError("socket release needs measured robot feedback")
        self.executor = executor
        self.planner = planner
        self.read_state = read_state
        self.path_limits = path_limits
        self.successful_extraction = successful_extraction
        self._prepared: _PreparedRelease | None = None

    def prepare(self, live, runner, decision, handoff_report_path: Path,
                *, replace_same_attempt: bool = False) -> Path:
        """Preflight opening and exit before the robot enters the socket."""
        if (runner is not live.opened.runner or
                runner.current_decision() != decision or
                decision.action != "await_guarded_insertion_and_observation" or
                runner.active_attempt is None):
            raise ValueError("release preflight belongs to another live attempt")
        same_attempt = (self._prepared is not None and
                        self._prepared.attempt_id ==
                        runner.active_attempt.attempt_id)
        if same_attempt and not replace_same_attempt:
            raise ValueError("release preflight belongs to another live attempt")
        revision = self._prepared.revision + 1 if same_attempt else 0
        folder_name = ("socket_release_plan" if revision == 0 else
                       f"socket_release_plan_replan_{revision:03d}")
        report = plan_socket_release_exit(
            runner=runner, planner=self.planner,
            handoff_report_path=handoff_report_path,
            limits=self.path_limits,
            output_dir=Path(runner._attempt_dir) / folder_name)
        verified, paths = verify_socket_release_plan(report)
        # The insertion stroke follows immediately. Keep the already verified
        # plan in memory so release does not re-read meshes and archives while
        # the robot is at the socket.
        self._prepared = _PreparedRelease(
            runner.active_attempt.attempt_id, report, _sha(report),
            verified, paths, revision)
        if self.successful_extraction is not None:
            kwargs = {"runner": runner, "release_plan_path": report}
            if revision:
                kwargs["revision"] = revision
            self.successful_extraction.prepare(**kwargs)
        return report

    def __call__(self, live, runner, decision, execution: dict) -> Path:
        if (runner is not live.opened.runner or
                runner.current_decision() != decision or
                decision.action != "await_guarded_insertion_and_observation" or
                runner.active_attempt is None or
                self._prepared is None or
                self._prepared.attempt_id != runner.active_attempt.attempt_id or
                execution.get("grasp_held") is not True):
            raise ValueError("socket release needs this completed held stroke")
        normal_completion = execution.get("safety_abort") is False
        force_stop_release = (
            execution.get("safety_abort") is True and
            execution.get("force_limit_exceeded") is True and
            execution.get("force_limit_action") == "release_and_continue" and
            execution.get("retreat_completed") is False)
        if not (normal_completion or force_stop_release):
            raise ValueError("socket release needs this completed held stroke")
        prepared = self._prepared
        report_path = prepared.report_path
        report, paths = prepared.report, prepared.paths
        handoff = json.loads(Path(report["handoff"]["path"]).read_text(
            encoding="utf-8"))
        scene_sha = hashlib.sha256(json.dumps(
            release_collision_scene(runner, handoff), sort_keys=True,
            allow_nan=False).encode()).hexdigest()
        if scene_sha != report["fixed_scene_sha256"]:
            raise ValueError("frozen socket world changed after release preflight")
        if execution.get("axial_handoff") != report["handoff"]:
            raise ValueError("release plan belongs to another axial stroke")
        metric_ref = execution.get("metric_record")
        if not isinstance(metric_ref, dict):
            raise ValueError("release needs a bound stock force metric")
        metric_path = Path(metric_ref["path"]).expanduser().resolve()
        if (_sha(metric_path) != metric_ref.get("sha256") or
                metric_path.parent != Path(runner._attempt_dir).resolve()):
            raise ValueError("release metric changed after the stroke")
        metric, _, _ = _metric_record(
            metric_path, attempt_id=runner.active_attempt.attempt_id,
            candidate_id=runner.active_attempt.candidate_id,
            session_calibration_sha256=runner.session_sha256)
        if (metric["schema"] !=
                "precision_insertion_stock_force_execution_v1" or
                metric["measurement"]["safety_abort"] is not
                execution["safety_abort"] or
                metric.get("force_limit_action") !=
                execution.get("force_limit_action")):
            raise ValueError("socket release force state differs from execution")
        force_quality_ref = execution.get("force_quality_record")
        if force_quality_ref is not None:
            if not isinstance(force_quality_ref, dict):
                raise ValueError("socket release force-quality binding is invalid")
            force_quality_path = Path(
                force_quality_ref.get("path", "")).expanduser().resolve()
            if (not force_quality_path.is_file() or
                    force_quality_ref.get("sha256") != _sha(force_quality_path) or
                    force_quality_path.parent !=
                    Path(runner._attempt_dir).resolve()):
                raise ValueError("socket release force-quality record changed")
        spec = end_effector_spec(report["end_effector"])
        if force_stop_release:
            terminal = np.asarray(
                execution.get("post_state", {}).get("full_q"),
                dtype=np.float64)
            if terminal.shape != (spec.full_dof,) or not np.isfinite(terminal).all():
                raise ValueError("force-stop release lacks its measured contact pose")
            original_arm = paths["axial_exit"][::-1, :spec.arm_dof]
            contact_exit_arm = reverse_executed_path(
                original_arm, terminal[:spec.arm_dof])
            axis_exit = np.column_stack((
                contact_exit_arm,
                np.tile(spec.open_q, (len(contact_exit_arm), 1))))
            open_waypoint = np.r_[terminal[:spec.arm_dof], spec.open_q]
        else:
            axis_exit = paths["axial_exit"].copy()
            open_waypoint = axis_exit[0]
        folder = Path(runner._attempt_dir)
        started_path = folder / "socket_release_started.json"
        failure_path = folder / "socket_release_failure.json"
        output = folder / "socket_release_execution.json"
        if any(path.exists() for path in (started_path, failure_path, output)):
            raise FileExistsError("this attempt already requested socket release")
        started_at = time.time()
        with started_path.open("x", encoding="utf-8") as stream:
            json.dump({"schema": "precision_insertion_socket_release_started_v1",
                       "attempt_id": runner.active_attempt.attempt_id,
                       "release_plan": {"path": str(report_path),
                                        "sha256": prepared.report_sha256},
                       "metric_record": metric_ref,
                       "started_at_s": started_at}, stream,
                      indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        phase = "open_hand"
        try:
            with timed("trial.release.open_hand", phase="trial", kind="motion"):
                # Stock release performs its usual controlled Inspire ramp.
                self.executor.release(None, open_to_init=True)
                live.clear_view.wait_for_open_hand(
                    open_waypoint, phase="socket_after_open")
            release_completed = time.time()
            phase = "axis_exit"
            with timed("trial.release.axis_exit", phase="trial", kind="motion"):
                live.clear_view._follow_autodex(axis_exit.copy())
                live.clear_view._verify_release_waypoint(
                    axis_exit[-1], phase="socket_axis_exit",
                    require_open=True)
            phase = "clear_view_retract"
            with timed("trial.release.clear_view_retract", phase="trial",
                       kind="motion"):
                live.clear_view._follow_autodex(paths["retract"].copy())
                final = live.clear_view.verify_state(
                    self.read_state(), phase="socket_release_clear_view")
            clear_completed = time.time()
            if not started_at < release_completed <= clear_completed:
                raise RuntimeError("release/clear-view feedback is not ordered")
            record = {
                "schema": RELEASE_SCHEMA,
                "attempt_id": runner.active_attempt.attempt_id,
                "candidate_id": runner.active_attempt.candidate_id,
                "session_calibration_sha256": runner.session_sha256,
                "status": "released_and_clear_view",
                "release_origin": (
                    "force_limit_contact_pose" if force_stop_release else
                    "completed_axial_endpoint"),
                "force_limit_exceeded": force_stop_release,
                "force_limit_action": execution.get("force_limit_action"),
                "guarded_execution": {"path": str(metric_path),
                                      "sha256": _sha(metric_path)},
                "force_quality_record": force_quality_ref,
                "release_plan": {"path": str(report_path),
                                 "sha256": prepared.report_sha256},
                "started_at_s": started_at,
                "release_completed_at_s": release_completed,
                "clear_view_completed_at_s": clear_completed,
                "measurement": {"hand_open": True,
                                "clear_view_reached": True},
                "axis_exit_sample_count": len(axis_exit),
                "final_state": final.to_record(),
                "scope": "measured_open_clear_view_not_physical_insertion_depth",
                "robot_ready": False,
            }
            with output.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, indent=2, sort_keys=True,
                          allow_nan=False)
                stream.write("\n")
            verify_post_insertion_release(
                output, attempt_id=runner.active_attempt.attempt_id,
                candidate_id=runner.active_attempt.candidate_id,
                session_calibration_sha256=runner.session_sha256,
                guarded_execution_path=metric_path)
            self._prepared = None
            return output
        except Exception as exc:
            try:
                stop = self.executor.stop_and_acknowledge()
            except Exception as stop_exc:
                stop = {"acknowledged": False, "error": str(stop_exc)}
            with failure_path.open("x", encoding="utf-8") as stream:
                json.dump({
                    "schema": "precision_insertion_socket_release_failure_v1",
                    "attempt_id": runner.active_attempt.attempt_id,
                    "release_plan": str(report_path),
                    "phase": phase,
                    "error_type": type(exc).__name__, "error": str(exc),
                    "stop_acknowledgement": stop,
                }, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
            raise
