"""Restore a failed attempt's key through the same live AutoDex run.

The active route starts from the key already released after the 20 mm stroke,
perceives it from clear view, and reuses the AutoDex reset/repose machinery to
restore the trial-start tabletop pose and position.  The historical held-key
return implementation remains available internally for recorded artifacts,
but is not exposed by the current action map.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Callable, Mapping
from uuid import uuid4

import numpy as np
from autodex.utils.robot_config import FR3_CLEAR_VIEW

from .action_loop import ActionHandler
from .assets import AssetPaths
from .failed_return_evidence import verify_failed_return_execution
from .geometry import validate_se3
from .live_key_trial import capture_returned_key_for_reset
from .live_robot_state import LiveRobotState
from .original_pose_restoration import (
    original_center_release_xy, plan_original_pose_restoration,
)
from .repose_artifacts import write_repose_preflight_artifacts
from .repose_execution_evidence import verify_repose_execution_evidence
from .recovery_occupancy import classify_key_bore_occupancy
from .session_policy import SessionDecision
from .timing_profile import timed


_CAPTURE_KEYS = frozenset({
    "maximum_multiview_center_error_mm",
    "maximum_multiview_angle_error_deg",
    "maximum_socket_mask_overlap_fraction",
    "socket_projection_dilation_px", "minimum_refinement_iou",
    "max_key_state_skew_s", "capture_timeout_s", "image_write_timeout_s",
})
_CAPTURE_OPTIONAL = frozenset({
    "silhouette_iterations", "silhouette_loss_threshold",
    "registered_key_assistance", "request_id_factory",
})
_RETURN_KEYS = frozenset({
    "release_height_m", "minimum_rest_socket_clearance_m",
    "minimum_board_edge_clearance_m", "minimum_release_key_clearance_m",
    "max_withdrawal_state_gap_s", "max_arm_hand_skew_s",
    "max_hand_command_error_raw", "max_arm_velocity_rad_s",
})
_LANDING_KEYS = frozenset({
    "max_pose_error_deg", "max_return_center_shift_m",
    "support_tolerance_m", "minimum_rest_socket_clearance_m",
    "minimum_board_edge_clearance_m",
})


@dataclass
class LiveHeldReturnHandlers:
    """One action boundary from failed insertion to observed reset landing.

    The current action observes the released key and restores it with the
    existing reset/repose planner. A stock force-stop ascent also routes here
    with its saved withdrawal and the stock held-return execution recorder.
    The key captures reuse the session's stock cameras.
    """

    live: object
    planner: object
    limits: object
    state_for_observation: Callable
    key_prompt: str
    capture_parameters: Mapping[str, object]
    return_parameters: Mapping[str, object]
    landing_parameters: Mapping[str, object]
    withdraw_guarded: Callable | None = None
    record_execution: Callable | None = None
    capture_id_factory: Callable[[], str] = lambda: f"reset_{uuid4().hex}"
    read_state: Callable[[], LiveRobotState] | None = None
    reuse_withdrawal: Callable[[], tuple[str, LiveRobotState, Path] | None] | None = None
    execute_restoration: Callable | None = None
    recover_corrected_hold_motion: Callable | None = None
    restoration_height_cm: int = 12
    max_restoration_attempts: int = 3

    def __post_init__(self) -> None:
        if (not callable(self.state_for_observation) or
                not callable(self.capture_id_factory) or
                not isinstance(self.key_prompt, str) or
                not self.key_prompt.strip()):
            raise TypeError("held-return handler needs commissioned callbacks and prompt")
        if (self.restoration_height_cm not in (4, 8, 12) or
                type(self.max_restoration_attempts) is not int or
                self.max_restoration_attempts < 1):
            raise ValueError("restoration height/attempt budget is invalid")
        if self.execute_restoration is not None and not callable(
                self.execute_restoration):
            raise TypeError("restoration executor must be callable")
        for name, provided, required, optional in (
                ("capture", self.capture_parameters, _CAPTURE_KEYS,
                 _CAPTURE_OPTIONAL),
                ("return", self.return_parameters, _RETURN_KEYS,
                 frozenset()),
                ("landing", self.landing_parameters, _LANDING_KEYS, frozenset())):
            if not isinstance(provided, Mapping):
                raise TypeError(f"{name} limits must be a mapping")
            missing = required - provided.keys()
            unknown = provided.keys() - required - optional
            if missing or unknown:
                raise ValueError(
                    f"{name} limits missing {sorted(missing)} or unknown "
                    f"{sorted(unknown)}")

    def _capture_landing(
            self, runner, launch, decision, *, allow_socket_overlap=False):
        capture_id = self.capture_id_factory()
        parameters = dict(self.capture_parameters)
        if allow_socket_overlap:
            # The commissioned extraction has already closed empty. A key on
            # the rim can legitimately overlap the projected socket in every
            # view, so retain those views for the ordinary multiview CAD fit.
            # This changes only the recovery capture; normal tabletop captures
            # keep the configured socket-mask veto.
            parameters["maximum_socket_mask_overlap_fraction"] = 0.999
        with timed("recovery.key_capture", phase="recovery", kind="camera",
                   capture_id=capture_id):
            return capture_returned_key_for_reset(
                runner=runner, clear_view=self.live.clear_view,
                init_orchestrator=self.live.cameras.init_orchestrator,
                acquisition_metadata_for_request=(
                    self.live.cameras.acquisition_metadata_for_request),
                state_for_observation=self.state_for_observation,
                capture_root=launch.capture_root,
                key_evidence_dir=(runner.output_dir / "reset_key_captures" /
                                  capture_id),
                capture_id=capture_id,
                calibrated_camera_ids=set(launch.camera_ids),
                intrinsics_full=launch.intrinsics_full,
                extrinsics_full=launch.extrinsics_full,
                image_hw=launch.image_hw, key_prompt=self.key_prompt,
                view_limits=launch.view_limits,
                expected_action=decision.action,
                **parameters)

    def restore_until_original(self, runner, decision, landed, launch):
        """Correct a misplaced key inside the same failed physical attempt."""
        restoration_logs = []
        for index in range(self.max_restoration_attempts):
            geometry = runner.reset_landing_geometry(
                key_observation=landed.observation,
                max_pose_error_deg=self.landing_parameters["max_pose_error_deg"])
            if (geometry["classification"]["stem"] ==
                    geometry["target_pose_stem"] and
                    geometry["center_xy_displacement_m"] <=
                    self.landing_parameters["max_return_center_shift_m"]):
                break
            with timed("recovery.restore_attempt", phase="recovery",
                       restoration_index=index):
                restoration_log, completed_at = self._restore_original(
                    runner, decision, landed, index)
            restoration_logs.append(restoration_log)
            landed = self._capture_landing(runner, launch, decision)
            if landed.observation.acquisition_interval_s[0] <= completed_at:
                raise ValueError("restoration key image precedes placement release")
        return landed, tuple(restoration_logs)

    def _restore_original(self, runner, decision, landed, index: int
                          ) -> tuple[Path, float]:
        if not callable(self.execute_restoration):
            raise RuntimeError(
                "original-pose restoration needs a commissioned reset executor")
        geometry = runner.reset_landing_geometry(
            key_observation=landed.observation,
            max_pose_error_deg=self.landing_parameters["max_pose_error_deg"])
        source_stem = str(geometry["classification"]["stem"])
        target_stem = str(geometry["target_pose_stem"])
        target_pose_robot = np.asarray(
            geometry["original_T_robot_key"], dtype=float).copy()
        release_height_candidates_m = (0.0,)
        if source_stem != target_stem:
            # Match the commissioned campaign normalizer: do not ask one
            # rigid grasp to both reorient a lying cylinder and translate it
            # across the table. First change only the tabletop class at the
            # currently observed physical centre. The next fresh capture in
            # restore_until_original then performs the upright-to-upright XY
            # relocation. This also keeps the socket-near pickup local.
            center_local = np.asarray(
                geometry["key_center_local_m"], dtype=float)
            landed_pose = np.asarray(
                geometry["landed_T_robot_key"], dtype=float)
            landed_center = (
                landed_pose[:3, :3] @ center_local + landed_pose[:3, 3])
            target_offset = target_pose_robot[:3, :3] @ center_local
            target_pose_robot[:2, 3] = (
                landed_center[:2] - target_offset[:2])
            release_height_candidates_m = (.005, .010, .015, .020)
        with timed("recovery.restore_plan", phase="recovery", kind="planning",
                   restoration_index=index):
            plan, scene = plan_original_pose_restoration(
                planner=self.planner, shared_root=runner.shared_root,
                mode=runner.mode, calibration=runner.calibration,
                catalog=runner.catalog, key_observation=landed.observation,
                measured_start_q=landed.state.full_q,
                start_q_timestamp_s=landed.state.sample_timestamp_s,
                max_state_skew_s=self.capture_parameters["max_key_state_skew_s"],
                target_pose_stem=geometry["target_pose_stem"],
                target_xy_robot_m=original_center_release_xy(
                    shared_root=runner.shared_root, mode=runner.mode,
                    target_pose_stem=geometry["target_pose_stem"],
                    original_center_xy_robot_m=(
                        geometry["original_center_xy_robot_m"]),
                    key_center_local_m=geometry["key_center_local_m"]),
                target_pose_robot=target_pose_robot,
                release_height_m=release_height_candidates_m[0],
                release_height_candidates_m=release_height_candidates_m,
                release_height_cm=self.restoration_height_cm,
                max_pose_error_deg=self.landing_parameters["max_pose_error_deg"],
                minimum_rest_socket_clearance_m=(
                    self.landing_parameters["minimum_rest_socket_clearance_m"]),
                minimum_board_edge_clearance_m=(
                    self.landing_parameters["minimum_board_edge_clearance_m"]),
                minimum_release_key_clearance_m=(
                    self.return_parameters["minimum_release_key_clearance_m"]),
                retreat_goal_arm_q=np.asarray(FR3_CLEAR_VIEW, dtype=float),
                limits=self.limits,
                preferred_candidate_key=tuple(
                    runner.active_attempt.candidate_id.split("/")))
        folder = Path(runner._attempt_dir) / "reset_restoration" / f"{index:03d}"
        inputs = folder / "inputs"
        inputs.mkdir(parents=True, exist_ok=False)
        key_file = inputs / "key_pose_world.npy"
        state_file = inputs / "live_start_q.npy"
        limits_file = inputs / "limits.json"
        np.save(key_file, landed.observation.pose_world)
        np.save(state_file, landed.state.full_q)
        limits_file.write_text(json.dumps(vars(self.limits), indent=2) + "\n",
                               encoding="utf-8")
        report = write_repose_preflight_artifacts(
            result=plan, trial_scene=scene, output_dir=folder / "preflight",
            source_files={
                "session": runner.output_dir / "frozen_session_calibration.json",
                "catalog": runner.output_dir / "endpoint_catalog.json",
                "key_pose_world": key_file, "live_start_q": state_file,
                "limits": limits_file}) / "report.json"
        if plan.status != "nominal_reset_preflight_pass_drop_unobserved":
            raise RuntimeError(
                f"original-pose restoration unavailable: {plan.status}; "
                f"report={report}")
        with timed("recovery.restore_motion", phase="recovery", kind="motion",
                   restoration_index=index):
            execution = Path(self.execute_restoration(
                runner, decision, plan, report)).expanduser().resolve()
        verified = verify_repose_execution_evidence(
            path=execution, attempt_id=runner.active_attempt.attempt_id,
            attempt_started_at_s=runner.active_attempt.started_at_s,
            preflight_report_path=report,
            preflight_report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
            session_calibration_sha256=runner.session_sha256,
            selected_seed=plan.selected_seed)
        return execution, float(verified["release_completed_at_s"])

    def recover(self, runner, decision: SessionDecision) -> None:
        if not callable(self.record_execution):
            raise RuntimeError("held return needs an execution recorder")
        if (runner is not self.live.opened.runner or
                not isinstance(decision, SessionDecision) or
                decision.action != "recover_held_key_then_reobserve" or
                runner.current_decision() != decision):
            raise ValueError("held return belongs to another session or decision")
        withdrawal = None
        if callable(self.reuse_withdrawal) and callable(self.read_state):
            previous = self.reuse_withdrawal()
            if previous is not None:
                if (not isinstance(previous, tuple) or len(previous) != 3 or
                        previous[0] != runner.active_attempt.attempt_id or
                        not isinstance(previous[1], LiveRobotState)):
                    raise ValueError("reused withdrawal belongs to another attempt")
                current = self.read_state()
                if not isinstance(current, LiveRobotState):
                    raise TypeError("reused withdrawal needs measured robot state")
                if current.sample_timestamp_s <= previous[1].sample_timestamp_s:
                    raise ValueError("reused withdrawal needs newer measured state")
                withdrawal = (current, previous[2])
        if withdrawal is None:
            if not callable(self.withdraw_guarded):
                raise RuntimeError("held return lacks a completed axis withdrawal")
            withdrawal = self.withdraw_guarded(runner, decision)
        if (not isinstance(withdrawal, tuple) or len(withdrawal) != 2 or
                not isinstance(withdrawal[0], LiveRobotState)):
            raise TypeError("guarded withdrawal must return measured state and log")
        withdrawn_state, withdrawal_path = withdrawal
        held, release, report_path = runner.prepare_failed_insertion_return(
            planner=self.planner, withdrawn_state=withdrawn_state,
            withdrawal_evidence_path=Path(withdrawal_path),
            limits=self.limits, **self.return_parameters)
        invoked = False

        def run_planned_return(evidence_sink=None):
            nonlocal invoked
            if invoked:
                raise RuntimeError("held-key return motion can run only once")
            invoked = True
            return self.live.clear_view.complete_failed_insertion_return_with_autodex(
                held_plan=held, release_plan=release,
                planner=self.planner,
                **({"evidence_sink": evidence_sink}
                   if evidence_sink is not None else {}))

        execution_path = Path(self.record_execution(
            run_planned_return, report_path, runner, decision)).expanduser()
        if not invoked:
            raise ValueError("controller recorder skipped the physical return")
        attempt = runner.active_attempt
        if attempt is None:
            raise ValueError("held return lost its active attempt")
        verified = verify_failed_return_execution(
            path=execution_path, attempt_id=attempt.attempt_id,
            candidate_id=attempt.candidate_id,
            attempt_started_at_s=attempt.started_at_s,
            session_calibration_sha256=runner.session_sha256,
            catalog_sha256=runner.catalog_sha256)
        if verified["plan_report"]["path"] != str(Path(report_path).resolve()):
            raise ValueError("controller executed another failed-return plan")
        launch = self.live.cameras.launch
        landed = self._capture_landing(runner, launch, decision)
        landed, restoration_logs = self.restore_until_original(
            runner, decision, landed, launch)
        runner.observe_reset_landing(
            key_observation=landed.observation,
            key_evidence_dir=landed.key_evidence_dir,
            recovery_log_path=execution_path,
            timestamp_s=landed.observation.acquisition_interval_s[1],
            restoration_evidence_paths=restoration_logs,
            **dict(self.landing_parameters))

    def recover_released(self, runner, decision: SessionDecision) -> None:
        """Observe the released key, then repose/reorient it to trial start."""
        if (runner is not self.live.opened.runner or
                not isinstance(decision, SessionDecision) or
                decision.action != "recover_released_key_then_reobserve" or
                runner.current_decision() != decision or
                runner.active_attempt is None):
            raise ValueError("released-key recovery belongs to another attempt")
        if not callable(self.read_state):
            raise RuntimeError("released-key recovery needs measured clear-view state")
        insertion = next((
            event for event in reversed(runner.active_attempt.events)
            if event["stage"] == "insertion_success"), None)
        if insertion is None or insertion["value"] is not False:
            raise ValueError("released-key recovery requires observed insertion failure")
        refs = insertion["evidence_refs"]
        release_path = Path(refs.get("release_execution", "")).expanduser().resolve()
        if not release_path.is_file():
            raise ValueError("released-key recovery lacks the post-stroke release log")
        measured = self.read_state()
        if not isinstance(measured, LiveRobotState):
            raise TypeError("released-key recovery needs measured robot feedback")
        measured = self.live.clear_view.verify_state(
            measured, phase="released_failure_clear_view")
        verified_at_s = time.time()
        folder = Path(runner._attempt_dir)
        recovery_path = folder / "released_failure_clear_view.json"
        record = {
            "schema": "precision_insertion_released_failure_clear_view_v1",
            "attempt_id": runner.active_attempt.attempt_id,
            "candidate_id": runner.active_attempt.candidate_id,
            "completed_at_s": verified_at_s,
            "hand_open": True,
            "clear_view_reached": True,
            "measured_state": measured.to_record(),
            "poststroke_release": {
                "path": str(release_path),
                "sha256": hashlib.sha256(release_path.read_bytes()).hexdigest(),
            },
            "scope": "released_key_ready_for_fresh_perception_and_restoration",
            "robot_ready": False,
        }
        with recovery_path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        launch = self.live.cameras.launch
        landed = self._capture_landing(runner, launch, decision)
        landed, restoration_logs = self.restore_until_original(
            runner, decision, landed, launch)
        runner.observe_reset_landing(
            key_observation=landed.observation,
            key_evidence_dir=landed.key_evidence_dir,
            recovery_log_path=recovery_path,
            timestamp_s=landed.observation.acquisition_interval_s[1],
            restoration_evidence_paths=restoration_logs,
            **dict(self.landing_parameters))

    def _terminal_bore_occupancy(self, runner, key_pose_robot) -> dict:
        geometry_path = AssetPaths(
            runner.shared_root, runner.mode).task_geometry
        geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
        socket_pose = getattr(runner, "_online_socket_pose_robot", None)
        if socket_pose is None:
            socket_pose = runner.calibration.socket_pose_robot
        return classify_key_bore_occupancy(
            key_pose_robot=validate_se3(
                key_pose_robot, name="terminal recovery T_robot_key"),
            socket_pose_robot=validate_se3(
                socket_pose, name="terminal recovery T_robot_socket"),
            task_geometry=geometry)

    def reset_unlabeled_terminal(
            self, runner, decision: SessionDecision, *,
            successful_extraction=None, result=None) -> Path:
        """Restore the actually observed key after an unlabeled physical trial.

        No outcome verdict is available in this mode. The post-stroke release
        and clear-view motion have completed, so observe the key's current 6D
        pose and reuse the collision-aware restoration planner. This is
        campaign housekeeping and deliberately does not record a task label.
        """
        if (runner is not self.live.opened.runner or
                not isinstance(decision, SessionDecision) or
                decision.action != "session_success" or
                runner.current_decision() != decision or
                runner.active_attempt is None):
            raise ValueError(
                "unlabeled terminal reset needs this completed attempt")
        if not callable(self.read_state):
            raise RuntimeError(
                "unlabeled terminal reset needs measured clear-view state")
        folder = Path(runner._attempt_dir).expanduser().resolve()
        release_path = folder / "socket_release_execution.json"
        if not release_path.is_file():
            raise FileNotFoundError(
                "unlabeled terminal reset lacks post-stroke release evidence")
        output = folder / "unlabeled_terminal_reset.json"
        started = folder / "unlabeled_terminal_reset_started.json"
        if output.exists() or started.exists():
            raise FileExistsError("unlabeled terminal reset already started")
        measured = self.live.clear_view.verify_state(
            self.read_state(), phase="unlabeled_terminal_clear_view")
        started_at_s = time.time()
        with started.open("x", encoding="utf-8") as stream:
            json.dump({
                "schema": (
                    "precision_insertion_unlabeled_terminal_reset_started_v1"),
                "attempt_id": runner.active_attempt.attempt_id,
                "candidate_id": runner.active_attempt.candidate_id,
                "poststroke_release": {
                    "path": str(release_path),
                    "sha256": hashlib.sha256(
                        release_path.read_bytes()).hexdigest(),
                },
                "measured_clear_view_state": measured.to_record(),
                "started_at_s": started_at_s,
                "scope": (
                    "physical_reset_after_unlabeled_trial_not_task_outcome"),
            }, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        # Always attempt the already commissioned socket extraction first.
        # A released key can be seated in the bore or standing on the rim; in
        # either case its SAM mask legitimately overlaps the socket projection.
        # Asking tabletop perception to classify that image before extraction
        # makes the socket-exclusion gate prevent the recovery that would clear
        # the overlap. The extractor has its own measured Robotiq contact check
        # and returns to clear view after an empty close.
        if successful_extraction is None or result is None:
            raise RuntimeError(
                "no-label terminal reset needs the existing extractor")
        extraction_path = None
        extraction_plan_failure = None
        try:
            extraction_path = Path(successful_extraction.execute(
                live=self.live, runner=runner, result=result)).resolve()
        except RuntimeError as exc:
            # The commissioned seated-key extractor plans every motion before
            # touching the robot. If no complete seated extraction exists, the
            # released key may instead be standing on the rim/table. In that
            # one pre-motion case, continue with fresh multiview pose and the
            # usual collision-aware tabletop restoration. Runtime errors after
            # extraction starts are deliberately not swallowed.
            if not str(exc).startswith(
                    "no complete seated-key extraction plan:"):
                raise
            extraction_plan_failure = str(exc)
        extraction = (
            None if extraction_path is None else
            json.loads(extraction_path.read_text(encoding="utf-8")))
        if extraction is not None and extraction.get("status") != (
                "seated_key_not_found_left_for_fresh_perception"):
            record = {
                "schema": "precision_insertion_unlabeled_terminal_reset_v1",
                "attempt_id": runner.active_attempt.attempt_id,
                "candidate_id": runner.active_attempt.candidate_id,
                "status": "existing_seated_key_extraction_completed",
                "key_capture_id": None,
                "key_evidence_dir": None,
                "key_pose_world": None,
                "recovery_route": None,
                "extraction_execution": str(extraction_path),
                "restoration_evidence_paths": [],
                "completed_at_s": time.time(),
                "scope": (
                    "default_extraction_before_fresh_perception_"
                    "not_task_outcome_label"),
            }
            with output.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, indent=2, sort_keys=True,
                          allow_nan=False)
                stream.write("\n")
            return output

        launch = self.live.cameras.launch
        landed = self._capture_landing(
            runner, launch, decision, allow_socket_overlap=True)
        route = self._terminal_bore_occupancy(
            runner, landed.observation.pose_world)
        route_path = folder / "unlabeled_terminal_recovery_route.json"
        route_record = dict(route)
        route_record.update({
            "attempt_id": runner.active_attempt.attempt_id,
            "candidate_id": runner.active_attempt.candidate_id,
            "key_capture_id": landed.observation.capture_id,
            "key_evidence_dir": str(landed.key_evidence_dir),
            "selected_route": (
                "existing_seated_key_extraction"
                if route["intersects_bore"] else
                "existing_tabletop_repose"),
            "recorded_at_s": time.time(),
        })
        with route_path.open("x", encoding="utf-8") as stream:
            json.dump(route_record, stream, indent=2, sort_keys=True,
                      allow_nan=False)
            stream.write("\n")

        landed, restoration_logs = self.restore_until_original(
            runner, decision, landed, launch)
        record = {
            "schema": "precision_insertion_unlabeled_terminal_reset_v1",
            "attempt_id": runner.active_attempt.attempt_id,
            "candidate_id": runner.active_attempt.candidate_id,
            "status": (
                "restored_to_original_tabletop_pose"
                if restoration_logs else
                "already_at_original_tabletop_pose"),
            "key_capture_id": landed.observation.capture_id,
            "key_evidence_dir": str(landed.key_evidence_dir),
            "key_pose_world": np.asarray(
                landed.observation.pose_world, dtype=float).tolist(),
            "restoration_evidence_paths": [
                str(Path(path).expanduser().resolve())
                for path in restoration_logs],
            "recovery_route": str(route_path),
            "extraction_execution": (
                str(extraction_path) if extraction_path is not None else None),
            "extraction_plan_failure": extraction_plan_failure,
            "completed_at_s": time.time(),
            "scope": (
                "fresh_multiview_key_pose_collision_aware_reset_"
                "not_task_outcome_label"),
        }
        with output.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, sort_keys=True,
                      allow_nan=False)
            stream.write("\n")
        return output

    def recover_corrected(self, runner, decision: SessionDecision) -> None:
        """Undo executed XY/transfer/lift, then use the usual fresh reset."""
        if (runner is not self.live.opened.runner or
                not isinstance(decision, SessionDecision) or
                decision.action != "recover_corrected_hold_then_reobserve" or
                runner.current_decision() != decision or
                runner.active_attempt is None):
            raise ValueError("corrected held return belongs to another attempt")
        if not callable(self.recover_corrected_hold_motion):
            raise RuntimeError("corrected held return lacks its FR3 executor")
        recovery_path = Path(self.recover_corrected_hold_motion(
            self.live, runner, decision)).expanduser().resolve()
        launch = self.live.cameras.launch
        landed = self._capture_landing(runner, launch, decision)
        landed, restoration_logs = self.restore_until_original(
            runner, decision, landed, launch)
        runner.observe_reset_landing(
            key_observation=landed.observation,
            key_evidence_dir=landed.key_evidence_dir,
            recovery_log_path=recovery_path,
            timestamp_s=landed.observation.acquisition_interval_s[1],
            restoration_evidence_paths=restoration_logs,
            **dict(self.landing_parameters))

    def handlers(self) -> dict[str, ActionHandler]:
        return {
            "recover_held_key_then_reobserve": self.recover,
            "recover_corrected_hold_then_reobserve": self.recover_corrected,
            "recover_released_key_then_reobserve": self.recover_released,
        }
