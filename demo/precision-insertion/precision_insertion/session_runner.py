"""Evidence-only session supervisor for the independent insertion demo.

The supervisor connects the existing fresh-key v8 planner, observed attempt
labels, and next-step policy. It deliberately has no camera or motor adapter:
none of its decisions authorizes robot motion. Every attempt state is saved as
an immutable snapshot so a failed process cannot silently erase an observation.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Mapping, TYPE_CHECKING

import numpy as np

from .assets import AssetPaths
from .bounded_postlift import (
    BoundedPostLiftPreflight, plan_bounded_postlift_transfer,
    verify_bounded_postlift_preflight, write_bounded_postlift_preflight,
)
from .calibration import SessionCalibration
from .candidates import select_pose_candidates, validate_catalog_session
from .config import TaskMode
from .key_perception import (
    KeyPoseObservation, verify_key_capture_artifacts,
)
from .lift_checkpoint import (
    LiftCheckpoint, assess_lift_checkpoint, assess_raw_lift_checkpoint,
    verify_lift_checkpoint, write_lift_checkpoint,
)
from .geometry import validate_se3
from .guarded_axial_handoff import (
    prepare_guarded_axial_handoff as write_guarded_axial_handoff,
    verify_guarded_axial_handoff,
)
from .insertion_checkpoint import (
    _metric_record, assess_insertion_checkpoint, verify_insertion_checkpoint,
    write_insertion_checkpoint,
)
from .released_insertion_checkpoint import (
    assess_released_insertion_checkpoint,
    write_released_insertion_checkpoint,
)
from .endpoint import _load_mesh
from .end_effector import end_effector_spec, full_dof_end_effector_spec
from .failed_return_evidence import (
    verify_failed_return_execution, write_failed_return_plan,
)
from .live_robot_state import LiveRobotState
from .nominal_postlift import (
    NominalPostLiftPreflight, plan_nominal_postlift_transfer,
    verify_nominal_postlift_preflight, write_nominal_postlift_preflight,
)
from .observer import ImageVLM
from .raw_camera_capture import RawCameraCapture, verify_raw_camera_capture
from .outcome import InsertionEvidence, judge_insertion, resolve_insertion_outcome
from .path_audit import PathAuditLimits
from .pose_selection import classify_key_tabletop_pose
from .postlift_preflight import (
    PostLiftPreflight, plan_postlift_observed_transfer,
    write_postlift_preflight,
)
from .preinsert_checkpoint import (
    PreinsertCheckpoint, assess_preinsert_checkpoint,
    verify_preinsert_checkpoint, write_preinsert_checkpoint, _transfer_log,
    visible_held_transfer_return,
)
from .observed_retry_arrival_checkpoint import (
    ObservedRetryArrivalCheckpoint, assess_observed_retry_arrival,
    verify_observed_retry_arrival, write_observed_retry_arrival,
)
from .observed_retry_axial_handoff import (
    prepare_observed_retry_axial_handoff as write_observed_retry_axial_handoff,
    verify_observed_retry_axial_handoff,
)
from .records import AttemptRecord, begin_attempt
from .retry_session import (
    RetrySessionLimits, RetrySessionResult, UnobservedXYDiagnostic,
    GroundedXYDiagnostic, PreinsertXYDiagnostic,
    assess_grounded_xy_diagnostic, assess_saved_preinsert_xy_diagnostic,
    assess_and_plan_observed_xy_retry, assess_unobserved_xy_diagnostic,
    write_retry_session_artifacts, write_saved_preinsert_xy_artifacts,
)
from .timing_profile import timed
from .grounded_alignment import AlignmentLimits, NEXT_TRIAL_XY_MAX_STEP_M
from .xy_voting import VLM_XY_STEP_M
from .grounded_lateral import (
    GroundedLateralPreflight, plan_grounded_lateral_from_withdrawal,
    verify_grounded_lateral_preflight, write_grounded_lateral_preflight,
)
from .postshift_checkpoint import (
    PostShiftCheckpoint, assess_postshift_alignment,
    write_postshift_checkpoint,
)
from .postshift_insertion import (
    PostShiftInsertionPreflight, plan_postshift_insertion_preflight,
    verify_postshift_insertion_preflight, write_postshift_insertion_preflight,
)
from .postshift_path_handoff import (
    prepare_postshift_path_handoff as write_postshift_path_handoff,
    verify_postshift_path_handoff,
)
if TYPE_CHECKING:
    from .postshift_arrival_checkpoint import PostShiftArrivalCheckpoint
    from .postshift_arrival_replan import PostShiftArrivalReplan
from .repose_artifacts import write_repose_preflight_artifacts
from .repose_execution_evidence import verify_repose_execution_evidence
from .repose_preflight import (
    plan_repose_held_from_state, validate_repose_rest_target,
)
from .repose_release import plan_repose_release_exit
from .repose_transition import (
    ReposeTransitionPreflight, preflight_v8_repose_transition,
)
from .retry_preflight import XYRetryPreflight
from .session_policy import (
    SessionDecision, decide_after_attempt, decide_after_trial_preflight,
)
from .trial_preflight import (
    TrialPreflight, admitted_key_pose_robot, plan_admitted_key_trial,
    write_trial_preflight_artifacts,
)
from .table_surface import snap_mesh_pose_to_support_plane
from .xy_retry import XYRetryAssessment
from .uncertainty_margin import SurfaceDeviationBounds


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _digest(value: Mapping) -> str:
    return hashlib.sha256(json.dumps(
        dict(value), sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()


class SessionRunner:
    """Plan and record one frozen-socket session without executing motion.

    A physical caller must separately provide commissioned camera acquisition,
    robot/force control, post-lift measurement, and observed outcomes. In
    particular, a planning pass never creates a positive attempt label.
    """

    def __init__(
        self, *, mode: TaskMode, calibration: SessionCalibration,
        catalog: dict, shared_root: Path, output_dir: Path,
        max_xy_retries: int | None, xy_update_weight: float = 1.0,
        initial_preferred_candidate: tuple[str, str, str] | None = None,
        fixed_candidate: bool = False,
        excluded_candidates: tuple[tuple[str, str, str], ...] = (),
        upright_cylinder_only: bool = True,
    ) -> None:
        if max_xy_retries is not None and (
                type(max_xy_retries) is not int or max_xy_retries < 0):
            raise ValueError("max_xy_retries must be a nonnegative integer or None")
        if (not math.isfinite(float(xy_update_weight)) or
                not (xy_update_weight > 0 if mode.family == "cylinder"
                     else xy_update_weight >= 0)):
            raise ValueError("XY update weight must be positive for cylinder; square uses effective 0")
        if not isinstance(calibration, SessionCalibration):
            raise TypeError("session needs a frozen SessionCalibration")
        if type(upright_cylinder_only) is not bool:
            raise TypeError("upright_cylinder_only must be a boolean")
        validate_catalog_session(catalog, mode=mode,
                                 session_record=calibration.record)
        root = Path(shared_root).expanduser().resolve()
        if Path(catalog["shared_root"]).expanduser().resolve() != root:
            raise ValueError("catalogue and session shared roots differ")
        if not catalog.get("complete_scan"):
            raise ValueError("session needs a complete offline endpoint catalogue")
        if initial_preferred_candidate is not None:
            if (not isinstance(initial_preferred_candidate, tuple) or
                    len(initial_preferred_candidate) != 3 or
                    any(not isinstance(part, str) or not part
                        for part in initial_preferred_candidate) or
                    not any(tuple(row.get("key", ())) == initial_preferred_candidate
                            and row.get("eligible") is True
                            for row in catalog["candidates"])):
                raise ValueError("initial preferred candidate must be an eligible v8 catalog key")
        if type(fixed_candidate) is not bool:
            raise TypeError("fixed_candidate must be a boolean")
        if fixed_candidate and initial_preferred_candidate is None:
            raise ValueError("fixed_candidate requires an initial preferred candidate")
        if (fixed_candidate and
                initial_preferred_candidate in set(excluded_candidates)):
            raise ValueError("fixed candidate cannot also be excluded")
        if any(len(key) != 3 or any(not isinstance(part, str) or not part
                                   for part in key)
               for key in excluded_candidates):
            raise ValueError("excluded candidates must be scene/pose/grasp keys")
        target = Path(output_dir).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.mkdir(exist_ok=False)
        self.mode = mode
        self.calibration = calibration
        self.catalog = catalog
        self.shared_root = root
        self.output_dir = target
        # A live run placed under the stock AutoDex _pipeline_runs directory
        # keeps each physical episode at the sibling object root. Existing
        # run/attempts paths remain available to the live stage handlers.
        self._episode_root = (target.parent.parent
                              if target.parent.name == "_pipeline_runs" else None)
        self.exp_name = (self._episode_root.parent.parent.name
                         if self._episode_root is not None else None)
        # Square remains an offline planning mode, not an XY-learning mode.
        self.max_xy_retries = max_xy_retries if mode.family == "cylinder" else 0
        self.xy_update_weight = (float(xy_update_weight)
                                 if mode.family == "cylinder" else 0.0)
        self.upright_cylinder_only = upright_cylinder_only
        self.session_sha256 = _digest(calibration.record)
        self.catalog_sha256 = _digest(catalog)
        self._preflight: TrialPreflight | None = None
        self._preflight_report_path: Path | None = None
        self._preflight_report_sha256: str | None = None
        self._preflight_binding_path: Path | None = None
        self._preflight_binding_sha256: str | None = None
        self._measured_start_state_sha256: str | None = None
        self._repose_preflight: ReposeTransitionPreflight | None = None
        self._repose_report_path: Path | None = None
        self._repose_index = 0
        self._repose_search_exhausted = False
        self._same_capture_reset_rejects: set[tuple[int, str, str]] = set()
        self._key_evidence_dir: Path | None = None
        self._key_evidence_manifest_sha256: str | None = None
        self._attempt: AttemptRecord | None = None
        self._attempted: set[tuple[str, str, str]] = set()
        self._excluded_candidates = set(excluded_candidates)
        self._initial_preferred_candidate = initial_preferred_candidate
        self._fixed_candidate = fixed_candidate
        self._pending_next_trial_xy: dict | None = None
        self._future_xy_corrections_used = 0
        self._same_capture_planning_rejects: set[tuple[str, str, str]] = set()
        self._capture_id: str | None = None
        self._capture_timestamp_s = -math.inf
        self._capture_interval_end_s = -math.inf
        self._capture_observation_sha256: str | None = None
        self._used_attempt_ids: set[str] = set()
        self._preflight_index = 0
        self._attempt_index = 0
        self._socket_refresh_index = 0
        self._attempt_dir: Path | None = None
        self._postlift_preflight: (
            PostLiftPreflight | BoundedPostLiftPreflight |
            NominalPostLiftPreflight | None) = None
        self._postlift_report_path: Path | None = None
        self._postlift_report_sha256: str | None = None
        self._postlift_index = 0
        self._measured_lift_preflight = None
        self._measured_lift_report_path: Path | None = None
        self._measured_lift_report_sha256: str | None = None
        self._measured_lift_index = 0
        self._preinsert_checkpoint: PreinsertCheckpoint | None = None
        self._preinsert_report_path: Path | None = None
        self._preinsert_report_sha256: str | None = None
        self._preinsert_assessment_index = 0
        self._preinsert_frame_signatures: set[tuple] = set()
        self._preinsert_latest_exposure_s = -math.inf
        self._guarded_axial_index = 0
        self._lift_checkpoint: LiftCheckpoint | None = None
        self._lift_report_path: Path | None = None
        self._lift_report_sha256: str | None = None
        self._lift_execution_path: Path | None = None
        self._lift_execution_sha256: str | None = None
        self._lift_assessment_index = 0
        self._lift_assessed_capture_ids: set[str] = set()
        self._insertion_assessment_index = 0
        self._retry_assessment_index = 0
        self._lateral_preflight_index = 0
        self._lateral_used_diagnostic_reports: set[Path] = set()
        self._postshift_checkpoint_index = 0
        self._postshift_used_capture_dirs: set[Path] = set()
        self._postshift_saved_reports: set[Path] = set()
        self._postshift_20mm_used_reports: set[Path] = set()
        self._postshift_20mm_index = 0
        self._postshift_handoff_used_reports: set[Path] = set()
        self._postshift_handoff_index = 0
        self._postshift_saved_handoffs: set[Path] = set()
        self._postshift_arrival_used_capture_dirs: set[Path] = set()
        self._postshift_arrival_saved_reports: set[Path] = set()
        self._postshift_arrival_index = 0
        self._postshift_arrival_replan_used_reports: set[Path] = set()
        self._postshift_arrival_replan_saved_reports: set[Path] = set()
        self._postshift_arrival_replan_committed_reports: set[Path] = set()
        self._postshift_arrival_replan_index = 0
        self._retry_axial_handoff_used_reports: set[Path] = set()
        self._retry_axial_handoff_index = 0
        self._write_exclusive(
            target / "frozen_session_calibration.json", calibration.record)
        self._write_exclusive(target / "endpoint_catalog.json", catalog)
        self._write_exclusive(target / "session_run.json", {
            "schema": "precision_insertion_session_runner_v1",
            "exp_name": self.exp_name,
            "mode": {"family": mode.family, "gap_mm": mode.gap_mm,
                     "key_object": mode.key_object,
                     "socket_object": mode.socket_object},
            "session_calibration_sha256": self.session_sha256,
            "catalog_sha256": self.catalog_sha256,
            "max_xy_retries": self.max_xy_retries,
            "xy_update_weight": self.xy_update_weight,
            "upright_cylinder_only": self.upright_cylinder_only,
            "initial_preferred_candidate": (None if initial_preferred_candidate is None
                                            else list(initial_preferred_candidate)),
            "fixed_candidate": fixed_candidate,
            "excluded_candidates": [list(key) for key in sorted(excluded_candidates)],
            "scope": "evidence_and_preflight_only_not_robot_motion_authorization",
            "robot_ready": False,
        })

    @staticmethod
    def _write_exclusive(path: Path, value: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")

    @property
    def socket_refresh_index(self) -> int:
        """Index of the next per-attempt socket measurement."""
        return self._socket_refresh_index

    def refresh_socket_calibration(
        self, calibration: SessionCalibration, *, evidence_dir: Path,
    ) -> Path:
        """Replace the planning socket pose before a new physical attempt.

        Completed attempts retain their original calibration hashes.  A
        pending next-trial XY command is a displacement in the old socket
        plane, so rotate that vector into the newly measured socket plane and
        bind it to the new calibration instead of averaging old and new poses.
        """
        if not isinstance(calibration, SessionCalibration):
            raise TypeError("socket refresh needs a loaded session calibration")
        if (self._capture_id is None or
                self.current_decision().action != "capture_fresh_key"):
            raise ValueError(
                "socket refresh is only allowed between physical attempts")
        evidence = Path(evidence_dir).expanduser()
        if not evidence.is_absolute():
            raise ValueError("socket refresh evidence path must be absolute")
        evidence = evidence.resolve()
        calibration_file = evidence / "session_calibration.json"
        manifest_file = evidence / "evidence_manifest.json"
        if not calibration_file.is_file() or not manifest_file.is_file():
            raise FileNotFoundError("socket refresh evidence is incomplete")
        validate_catalog_session(
            self.catalog, mode=self.mode, session_record=calibration.record)
        old = self.calibration
        old_hash = self.session_sha256
        new_hash = _digest(calibration.record)
        old_pose = validate_se3(old.socket_pose_robot, name="old socket pose")
        new_pose = validate_se3(
            calibration.socket_pose_robot, name="refreshed socket pose")
        delta_m = new_pose[:3, 3] - old_pose[:3, 3]
        axis_dot = float(np.clip(
            np.dot(old_pose[:3, 2], new_pose[:3, 2]), -1., 1.))
        axis_delta_deg = math.degrees(math.acos(axis_dot))

        pending = None
        if self._pending_next_trial_xy is not None:
            pending = deepcopy(self._pending_next_trial_xy)

            def rotate_socket_xy(field: str) -> None:
                value = np.asarray(pending[field], dtype=float)
                if value.shape != (2,) or not np.all(np.isfinite(value)):
                    raise ValueError(f"invalid pending XY field: {field}")
                world = old_pose[:3, :2] @ value
                pending[field] = (new_pose[:3, :2].T @ world).tolist()

            for field in (
                    "increment_socket_xy_m", "applied_step_socket_xy_m",
                    "prior_wrist_correction_socket_m",
                    "next_wrist_correction_socket_m"):
                rotate_socket_xy(field)
            pending["session_calibration_sha256"] = new_hash

        slot = self._socket_refresh_index
        output = self.output_dir / "socket_refreshes" / f"{slot:04d}"
        output.mkdir(parents=True, exist_ok=False)
        binding = output / "binding.json"
        self._write_exclusive(binding, {
            "schema": "precision_insertion_attempt_socket_refresh_v1",
            "index": slot,
            "source_evidence_dir": str(evidence),
            "source_calibration_path": str(calibration_file),
            "source_calibration_sha256": hashlib.sha256(
                calibration_file.read_bytes()).hexdigest(),
            "source_manifest_sha256": hashlib.sha256(
                manifest_file.read_bytes()).hexdigest(),
            "previous_session_calibration_sha256": old_hash,
            "session_calibration_sha256": new_hash,
            "translation_delta_robot_mm": (delta_m * 1000.).tolist(),
            "translation_delta_norm_mm": float(np.linalg.norm(delta_m) * 1000.),
            "socket_axis_delta_deg": axis_delta_deg,
            "pending_xy_rebound": pending is not None,
            "pending_next_trial_xy": pending,
            "scope": "latest_socket_pose_for_next_attempt_not_pose_average",
            "robot_ready": False,
        })
        self.calibration = calibration
        self.session_sha256 = new_hash
        self._pending_next_trial_xy = pending
        self._socket_refresh_index += 1
        return binding

    def _new_attempt_dir(self, attempt_id: str) -> Path:
        alias = self.output_dir / "attempts" / attempt_id
        if self._episode_root is None:
            alias.mkdir(parents=True, exist_ok=False)
            return alias
        actual = self._episode_root / attempt_id
        actual.mkdir(parents=True, exist_ok=False)
        alias.parent.mkdir(parents=True, exist_ok=True)
        alias.symlink_to(os.path.relpath(actual, alias.parent),
                         target_is_directory=True)
        return actual

    def _save_episode_result(self, attempt: AttemptRecord, state_path: Path) -> None:
        """Keep a compact stock-style result next to the append-only states."""
        assert self._attempt_dir is not None
        observed = attempt.labels["insertion_success"]
        reset = attempt.labels["reset_success"]
        status = (
            "observed_success" if observed is True else
            "observed_failure" if observed is False else
            "planning_stopped_before_insertion" if
            attempt.failure_code == "preinsert_path_unavailable" else
            "recovered_for_next_attempt" if reset is True else
            "reset_failed" if reset is False else
            "in_progress")
        record = {
            "schema": "precision_insertion_episode_result_v1",
            "episode_id": attempt.attempt_id,
            "exp_name": getattr(self, "exp_name", None),
            "attempt_type": ("repose" if attempt.candidate_id is None
                             else "insertion"),
            "status": status,
            "success": observed,
            "failure_code": attempt.failure_code,
            "candidate_id": attempt.candidate_id,
            "mode": {"family": self.mode.family, "gap_mm": self.mode.gap_mm,
                     "key_object": self.mode.key_object,
                     "socket_object": self.mode.socket_object},
            "started_at_s": attempt.started_at_s,
            "last_event_at_s": (attempt.events[-1]["timestamp_s"]
                                if attempt.events else None),
            "event_count": len(attempt.events),
            "labels": dict(attempt.labels),
            "diagnostic_labels": dict(attempt.diagnostic_labels),
            "latest_state": state_path.name,
            "latest_state_sha256": hashlib.sha256(state_path.read_bytes()).hexdigest(),
            "session_run": str(
                getattr(self, "output_dir", self._attempt_dir.parent) /
                "session_run.json"),
        }
        result = self._attempt_dir / "result.json"
        temporary = self._attempt_dir / "result.json.tmp"
        temporary.write_text(json.dumps(record, indent=2, sort_keys=True,
                                        allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(result)
        if getattr(self, "_episode_root", None) is not None:
            rows = []
            for path in sorted(self._episode_root.glob("*/result.json")):
                entry = json.loads(path.read_text(encoding="utf-8"))
                if entry.get("schema") == "precision_insertion_episode_result_v1":
                    rows.append({"episode_id": entry["episode_id"],
                                 "status": entry["status"],
                                 "success": entry["success"],
                                 "result": str(path)})
            summary = self._episode_root / "summary.json"
            temporary_summary = self._episode_root / "summary.json.tmp"
            temporary_summary.write_text(
                json.dumps(rows, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8")
            temporary_summary.replace(summary)

    @property
    def attempted_candidates(self) -> tuple[tuple[str, str, str], ...]:
        return tuple(sorted(self._attempted))

    @property
    def active_attempt(self) -> AttemptRecord | None:
        """Return a copy; observations must enter through the snapshot methods."""
        return deepcopy(self._attempt)

    def current_decision(self) -> SessionDecision:
        if self._attempt is not None:
            if (self._postlift_preflight is not None and
                    self._postlift_preflight.status ==
                    "sampled_postlift_preflight_pass" and
                    self._attempt.labels["grasp_success"] is True and
                    self._attempt.labels["preinsert_reached"] is None and
                    not any(event["stage"] == "preinsert_reached"
                            for event in self._attempt.events)):
                if (self._postlift_report_path is None or
                        not self._postlift_report_path.is_file() or
                        self._postlift_report_sha256 is None or
                        hashlib.sha256(
                            self._postlift_report_path.read_bytes()).hexdigest() !=
                        self._postlift_report_sha256):
                    return SessionDecision(
                        "stop_for_review", "postlift_report_changed", None)
                bounded = isinstance(
                    self._postlift_preflight, BoundedPostLiftPreflight)
                nominal = isinstance(
                    self._postlift_preflight, NominalPostLiftPreflight)
                # The saved plan is verified when written. Keep this decision
                # lookup cheap: execute_bound_held_transfer rechecks its
                # candidate, trajectory archive and source bytes immediately
                # before any motion, after the live start state is sampled.
                return SessionDecision(
                    "transfer_execution_gate_required",
                    ("bounded_postlift_path_planned_arrival_unobserved"
                     if bounded else
                     "nominal_postlift_path_planned_relation_unmeasured"
                     if nominal else
                     "observed_postlift_path_planned_arrival_unobserved"),
                    self._attempt.candidate_id,
                    (("commissioned_robot_and_force_limits",) +
                     (("verified_future_trial_surface_bounds",)
                      if bounded else ()) +
                     (("nominal_key_hand_is_an_unmeasured_hypothesis",)
                      if nominal else ()) +
                     ("independent_transfer_execution_evidence",
                      "fresh_preinsert_key_and_grip_observation")))
            if (isinstance(self._lift_checkpoint, LiftCheckpoint) and
                    self._lift_checkpoint.evidence_kind == "raw_visual" and
                    self._attempt.labels["grasp_success"] is True and
                    self._attempt.labels["preinsert_reached"] is None):
                return SessionDecision(
                    "held_relation_evidence_required",
                    "visible_grasp_with_nominal_v8_key_hand_hypothesis",
                    self._attempt.candidate_id,
                    ("selected_v8_grasp_relation_not_postgrasp_measurement",
                     "uncertainty_bounded_socket_endpoint_and_path_preflight"))
            return decide_after_attempt(
                self._attempt, max_xy_retries=(
                    None if self.max_xy_retries is None else max(
                        0, self.max_xy_retries -
                        self._future_xy_corrections_used)))
        if self._repose_search_exhausted:
            return SessionDecision(
                "stop_for_review", "directed_repose_targets_exhausted", None)
        if self._repose_preflight is not None:
            status = self._repose_preflight.status
            if status == "nominal_reset_preflight_pass_drop_unobserved":
                return SessionDecision(
                    "repose_execution_gate_required",
                    "nominal_repose_pick_place_only_landing_unobserved", None,
                    ("commissioned_robot_and_force_limits",
                     "fresh_key_and_joint_observation",
                     "nominal_v8_key_hand_relation_not_postgrasp_measurement",
                     "observed_release_and_landing_pose"))
            if status == "reset_seed_budget_exhausted":
                return SessionDecision(
                    "continue_repose_seed_preflight",
                    "pilot_prefix_is_not_reset_seed_exhaustion", None)
            if status == "held_reset_path_available_release_unplanned":
                return SessionDecision(
                    "preflight_repose_release",
                    "held_path_has_no_opening_or_retreat_preflight", None)
            if status in {"no_verified_reset_seed", "no_held_reset_path",
                          "no_nominal_reset_path"}:
                return SessionDecision(
                    "preflight_alternative_repose_cell", status, None)
            return SessionDecision(
                "stop_for_review", status, None)
        if self._preflight is not None:
            return decide_after_trial_preflight(self._preflight.to_record())
        return SessionDecision("capture_fresh_key", "frozen_socket_session_ready",
                               None, ("fresh_multiview_key_pose",
                                      "measured_franka_inspire_state"))

    def _can_plan_key(self, observation: KeyPoseObservation) -> None:
        if self._attempt is not None:
            action = self.current_decision().action
            if action != "reobserve_key_and_preflight":
                raise ValueError(
                    f"previous attempt has no verified return to key observation: {action}")
        if not isinstance(observation, KeyPoseObservation):
            raise TypeError("next trial needs an admitted multi-view key pose")
        if observation.phase != "tabletop":
            raise ValueError("new tabletop trial cannot use a held-key observation")
        timestamp = float(observation.selected_acquisition_timestamp_s)
        if not math.isfinite(timestamp):
            raise ValueError("key exposure timestamp must be finite")
        same_capture = observation.capture_id == self._capture_id
        if same_capture:
            if (self._preflight is None or self._attempt is not None or
                    self.current_decision().action !=
                    "continue_candidate_preflight" or
                    timestamp != self._capture_timestamp_s or
                    _digest(observation.to_record()) !=
                    self._capture_observation_sha256):
                raise ValueError("reusing a key frame is only allowed for a pilot prefix")
        elif timestamp <= self._capture_timestamp_s:
            raise ValueError("next trial requires a newer key camera acquisition")
        if (self._attempt is not None and self._attempt.events and
                observation.acquisition_interval_s[0] <=
                self._attempt.events[-1]["timestamp_s"]):
            raise ValueError("new key image predates the previous attempt outcome")

    def preflight_next_key(
        self, *, planner, key_observation: KeyPoseObservation,
        key_evidence_dir: Path,
        live_start_q, start_q_acquisition_timestamp_s: float,
        max_key_state_skew_s: float, limits, max_pose_error_deg: float,
        axial_waypoint_step_m: float, max_candidate_attempts: int | None = None,
        measured_start_state: LiveRobotState | None = None,
        measured_state_limits: Mapping[str, float] | None = None,
        **optional_planning_kwargs,
    ) -> TrialPreflight:
        """Run the existing v8 pickup/20 mm preflight for a fresh key pose.

        Failed planning candidates are skipped only while continuing the same
        capture's bounded pilot. A new key pose/state may make them feasible.
        Physical attempts are excluded for the remainder of this session,
        except the same candidate may be preferred once when a previous
        failed insertion supplied candidate/pose-bound next-trial XY advice.
        """
        self._can_plan_key(key_observation)
        evidence_dir = Path(key_evidence_dir).expanduser().resolve()
        manifest = verify_key_capture_artifacts(evidence_dir)
        saved_observation = json.loads((evidence_dir / "key_observation.json")
                                       .read_text(encoding="utf-8"))
        if (saved_observation != key_observation.to_record() or
                manifest["capture_id"] != key_observation.capture_id or
                manifest["request_id"] != key_observation.request_id):
            raise ValueError("saved key evidence does not match admitted pose")
        state_record = None
        if (measured_start_state is None) != (measured_state_limits is None):
            raise ValueError("measured state and validation limits must be paired")
        if measured_start_state is not None:
            if not isinstance(measured_start_state, LiveRobotState):
                raise TypeError("live preflight needs measured robot feedback")
            required = {"max_arm_hand_skew_s", "max_hand_command_error_raw",
                        "max_arm_velocity_rad_s"}
            if (not isinstance(measured_state_limits, Mapping) or
                    set(measured_state_limits) != required):
                raise ValueError("measured state validation limits are incomplete")
            measured_start_state.validate(**dict(measured_state_limits))
            state_record = measured_start_state.to_record()
            if (not np.array_equal(np.asarray(live_start_q, dtype=float),
                                   np.asarray(state_record["full_q"])) or
                    float(start_q_acquisition_timestamp_s) !=
                    state_record["sample_timestamp_s"]):
                raise ValueError("planner start joints differ from measured feedback")
            key_observation.require_state_alignment(
                state_timestamp_s=state_record["sample_timestamp_s"],
                maximum_skew_s=max_key_state_skew_s)
        validate_catalog_session(self.catalog, mode=self.mode,
                                 session_record=self.calibration.record)
        if (_digest(self.calibration.record) != self.session_sha256 or
                _digest(self.catalog) != self.catalog_sha256):
            raise ValueError("frozen session or endpoint catalogue changed")
        new_capture = key_observation.capture_id != self._capture_id
        exclusions = set(self._attempted) | self._excluded_candidates
        pending_xy = self._pending_next_trial_xy
        preferred = (self._initial_preferred_candidate
                     if self._fixed_candidate or self._capture_id is None else None)
        if self._fixed_candidate:
            assert preferred is not None
            # Repeatability experiments deliberately hold the grasp identity
            # fixed across fresh physical pickups.  A rejection from this
            # exact observation remains effective below; session-level
            # ``attempted`` history does not silently switch to another grasp.
            exclusions.discard(preferred)
            exclusions.update(
                tuple(row["key"])
                for row in self.catalog["candidates"]
                if tuple(row.get("key", ())) != preferred)
        if pending_xy is not None:
            preferred = tuple(pending_xy["candidate_id"].split("/"))
            # One new physical pickup of the same grasp is permitted even
            # though all other attempted v8 grasps remain excluded.
            if preferred not in self._excluded_candidates:
                exclusions.discard(preferred)
        if not new_capture:
            exclusions.update(self._same_capture_planning_rejects)
        if {"attempted", "covered_scenes", "mode", "calibration", "catalog",
            "shared_root", "key_pose_world", "key_observation_id",
            "key_capture_timestamp_s", "preferred_candidate",
            "upright_cylinder_only", "retry_candidate",
            "retry_pose_stem"} & optional_planning_kwargs.keys():
            raise ValueError("runner-owned planning inputs cannot be overridden")
        result = plan_admitted_key_trial(
            planner=planner, mode=self.mode, shared_root=self.shared_root,
            calibration=self.calibration, catalog=self.catalog,
            key_observation=key_observation, live_start_q=live_start_q,
            start_q_acquisition_timestamp_s=start_q_acquisition_timestamp_s,
            max_key_state_skew_s=max_key_state_skew_s, limits=limits,
            max_pose_error_deg=max_pose_error_deg,
            axial_waypoint_step_m=axial_waypoint_step_m,
            max_candidate_attempts=max_candidate_attempts,
            attempted=tuple(sorted(exclusions)), covered_scenes=(),
            preferred_candidate=preferred,
            upright_cylinder_only=self.upright_cylinder_only,
            retry_candidate=(preferred if pending_xy is not None else None),
            retry_pose_stem=(pending_xy["tabletop_pose_stem"]
                             if pending_xy is not None else None),
            retry_wrist_correction_socket_m=(
                tuple(pending_xy["next_wrist_correction_socket_m"])
                if pending_xy is not None else (0.0, 0.0)),
            **optional_planning_kwargs)
        # A failed insertion can leave the key lying down. Reorientation to
        # the advised tabletop class is an intermediate physical episode;
        # retain its correction until the next insertion attempt consumes it.
        if (result.session_calibration_sha256 != self.session_sha256 or
                result.catalog_sha256 != self.catalog_sha256 or
                result.key_observation_id != key_observation.capture_id):
            raise ValueError("trial preflight is not bound to this session and key")
        decide_after_trial_preflight(result.to_record())
        path = (self.output_dir / "trial_preflights" /
                f"{self._preflight_index:04d}")
        write_trial_preflight_artifacts(result, path)
        report_path = path / "report.json"
        if not report_path.is_file():
            raise ValueError("trial preflight artifact lacks its report")
        state_sha256 = None
        if state_record is not None:
            state_path = path / "measured_start_state.json"
            self._write_exclusive(state_path, {
                **state_record,
                "validation_limits": dict(measured_state_limits),
                "key_capture_id": key_observation.capture_id,
                "key_acquisition_interval_s": list(
                    key_observation.acquisition_interval_s),
            })
            state_sha256 = hashlib.sha256(state_path.read_bytes()).hexdigest()
        report_sha256 = hashlib.sha256(report_path.read_bytes()).hexdigest()
        binding_path = path / "key_evidence_binding.json"
        self._write_exclusive(binding_path, {
            "schema": "precision_insertion_trial_key_binding_v1",
            "key_capture_id": key_observation.capture_id,
            "key_evidence_dir": str(evidence_dir),
            "key_evidence_manifest_sha256": hashlib.sha256(
                (evidence_dir / "evidence_manifest.json").read_bytes()).hexdigest(),
            "key_observation_sha256": hashlib.sha256(
                (evidence_dir / "key_observation.json").read_bytes()).hexdigest(),
            "preflight_report_sha256": report_sha256,
            "measured_start_state_sha256": state_sha256,
            "session_calibration_sha256": self.session_sha256,
            "catalog_sha256": self.catalog_sha256,
            "robot_ready": False,
        })
        self._preflight_index += 1
        self._preflight = result
        self._preflight_report_path = report_path
        self._preflight_report_sha256 = report_sha256
        self._preflight_binding_path = binding_path
        self._preflight_binding_sha256 = hashlib.sha256(
            binding_path.read_bytes()).hexdigest()
        self._measured_start_state_sha256 = state_sha256
        self._repose_preflight = None
        self._repose_report_path = None
        self._repose_search_exhausted = False
        self._same_capture_reset_rejects.clear()
        self._key_evidence_dir = evidence_dir
        self._key_evidence_manifest_sha256 = hashlib.sha256(
            (evidence_dir / "evidence_manifest.json").read_bytes()).hexdigest()
        self._attempt = None
        self._attempt_dir = None
        self._postlift_preflight = None
        self._postlift_report_path = None
        self._postlift_report_sha256 = None
        self._postlift_index = 0
        self._measured_lift_preflight = None
        self._measured_lift_report_path = None
        self._measured_lift_report_sha256 = None
        self._measured_lift_index = 0
        self._preinsert_checkpoint = None
        self._preinsert_report_path = None
        self._preinsert_report_sha256 = None
        self._preinsert_assessment_index = 0
        self._preinsert_frame_signatures.clear()
        self._preinsert_latest_exposure_s = -math.inf
        self._lift_checkpoint = None
        self._lift_report_path = None
        self._lift_report_sha256 = None
        self._lift_execution_path = None
        self._lift_execution_sha256 = None
        self._lift_assessment_index = 0
        self._lift_assessed_capture_ids.clear()
        self._insertion_assessment_index = 0
        self._capture_id = key_observation.capture_id
        self._capture_timestamp_s = float(
            key_observation.selected_acquisition_timestamp_s)
        self._capture_interval_end_s = float(
            key_observation.acquisition_interval_s[1])
        self._capture_observation_sha256 = _digest(key_observation.to_record())
        if new_capture:
            self._same_capture_planning_rejects.clear()
        for row in result.attempted_candidates:
            key = tuple(row["key"])
            if key != result.selected_candidate_key:
                self._same_capture_planning_rejects.add(key)
        return result

    def verify_current_preflight_evidence(self) -> dict:
        """Recheck the exact saved plan, camera bundle and measured state.

        This is still not motion authorization. It closes the gap where an
        altered report could otherwise be rehashed when an attempt begins.
        """
        if (self._preflight is None or self._preflight_report_path is None or
                self._preflight_report_sha256 is None or
                self._preflight_binding_path is None or
                self._preflight_binding_sha256 is None or
                self._key_evidence_dir is None or
                self._key_evidence_manifest_sha256 is None):
            raise ValueError("no bound current trial preflight exists")
        report_path = self._preflight_report_path
        binding_path = self._preflight_binding_path
        if (not report_path.is_file() or
                hashlib.sha256(report_path.read_bytes()).hexdigest() !=
                self._preflight_report_sha256):
            raise ValueError("saved trial preflight report changed")
        if (not binding_path.is_file() or
                hashlib.sha256(binding_path.read_bytes()).hexdigest() !=
                self._preflight_binding_sha256):
            raise ValueError("saved key/preflight binding changed")
        binding = json.loads(binding_path.read_text(encoding="utf-8"))
        if (binding.get("preflight_report_sha256") !=
                self._preflight_report_sha256 or
                binding.get("measured_start_state_sha256") !=
                self._measured_start_state_sha256 or
                binding.get("session_calibration_sha256") !=
                self.session_sha256 or
                binding.get("catalog_sha256") != self.catalog_sha256 or
                binding.get("key_capture_id") !=
                self._preflight.key_observation_id or
                Path(binding.get("key_evidence_dir", "")).resolve() !=
                self._key_evidence_dir):
            raise ValueError("saved trial binding differs from its frozen inputs")
        if (_digest(self.calibration.record) != self.session_sha256 or
                _digest(self.catalog) != self.catalog_sha256):
            raise ValueError("frozen session or endpoint catalogue changed")
        verify_key_capture_artifacts(self._key_evidence_dir)
        manifest_path = self._key_evidence_dir / "evidence_manifest.json"
        if (not manifest_path.is_file() or
                hashlib.sha256(manifest_path.read_bytes()).hexdigest() !=
                self._key_evidence_manifest_sha256 or
                binding.get("key_evidence_manifest_sha256") !=
                self._key_evidence_manifest_sha256):
            raise ValueError("saved key capture changed after trial preflight")
        state_hash = self._measured_start_state_sha256
        if state_hash is not None:
            state_path = report_path.parent / "measured_start_state.json"
            if (not state_path.is_file() or
                    hashlib.sha256(state_path.read_bytes()).hexdigest() !=
                    state_hash):
                raise ValueError("saved measured start state changed")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if isinstance(self._preflight, TrialPreflight):
            artifacts = report.get("artifacts")
            if (not isinstance(artifacts, dict) or
                    not isinstance(artifacts.get("trial_scene"), str) or
                    not isinstance(artifacts.get("trial_scene_sha256"), str)):
                raise ValueError("trial preflight has no hashed scene artifact")
            if (self._preflight.insertion_plan is not None and
                    not isinstance(artifacts.get("planned_trajectories"), str)):
                raise ValueError("selected insertion plan has no hashed trajectories")
            for name in ("trial_scene", "planned_trajectories"):
                relative = artifacts.get(name)
                if relative is None:
                    continue
                artifact = (report_path.parent / relative).resolve()
                if (not artifact.is_relative_to(report_path.parent) or
                        not artifact.is_file() or
                        hashlib.sha256(artifact.read_bytes()).hexdigest() !=
                        artifacts.get(f"{name}_sha256")):
                    raise ValueError(f"trial preflight {name} artifact changed")
            expected = self._preflight.to_record()
            if {key: value for key, value in report.items()
                    if key != "artifacts"} != expected:
                raise ValueError("saved preflight differs from selected candidate")
        return {
            "report_sha256": self._preflight_report_sha256,
            "binding_sha256": self._preflight_binding_sha256,
            "measured_start_state_sha256": state_hash,
            "key_evidence_manifest_sha256": self._key_evidence_manifest_sha256,
        }

    def exhaust_repose_targets(self, attempted_choices: tuple[dict, ...]) -> None:
        """End a finite directed-reset search without inventing a landing."""
        decision = self.current_decision()
        if (decision.action not in {
                "preflight_repose", "continue_repose_seed_preflight",
                "preflight_repose_release", "preflight_alternative_repose_cell"}
                or self._attempt is not None or self._preflight is None or
                not isinstance(attempted_choices, tuple)):
            raise ValueError("repose exhaustion needs the active unexecuted key capture")
        for choice in attempted_choices:
            if (not isinstance(choice, dict) or
                    set(choice) != {"to_pose_stem", "height_cm",
                                    "release_xy_robot_m"} or
                    choice["to_pose_stem"] not in
                    self._preflight.repose_target_stems):
                raise ValueError("repose search contains an unrelated target")
        self._write_exclusive(
            self.output_dir / "repose_targets_exhausted.json", {
                "schema": "precision_insertion_repose_search_exhausted_v1",
                "key_capture_id": self._capture_id,
                "from_pose_stem": self._preflight.pose_class["stem"],
                "attempted_choices": list(attempted_choices),
                "last_decision": decision.to_record(),
                "scope": "finite_nominal_repose_search_no_robot_motion",
                "robot_ready": False,
            })
        self._repose_search_exhausted = True

    def preflight_repose(
        self, *, planner, key_observation: KeyPoseObservation,
        to_pose_stem: str, height_cm: int,
        release_xy_robot_m: tuple[float, float], live_start_q,
        start_q_acquisition_timestamp_s: float, max_state_skew_s: float,
        max_pose_error_deg: float,
        max_center_in_hand_drift_m: float | None = None,
        max_symmetry_axis_tilt_deg: float | None = None,
        minimum_rest_socket_clearance_m: float,
        minimum_board_edge_clearance_m: float, limits,
        reset_candidate_root: Path | None = None,
        max_seed_attempts: int | None = None,
        retreat_goal_arm_q=None,
        minimum_release_key_clearance_m: float | None = None,
    ) -> ReposeTransitionPreflight:
        """Connect a pose-exhausted trial to the existing directed v8 reset.

        The same saved key exposure may be reused only because no grasp or
        robot motion has occurred since the preceding insertion preflight.
        A result remains a nominal plan: landing must be observed separately.
        """
        if self.current_decision().action not in {
                "preflight_repose", "continue_repose_seed_preflight",
                "preflight_repose_release",
                "preflight_alternative_repose_cell"}:
            raise ValueError("repose requires observed current-pose candidate exhaustion")
        if self._preflight is None or self._key_evidence_dir is None or (
                self._key_evidence_manifest_sha256 is None):
            raise ValueError("repose lacks a bound fresh-key trial")
        self.verify_current_preflight_evidence()
        if (not isinstance(key_observation, KeyPoseObservation) or
                key_observation.capture_id != self._capture_id or
                _digest(key_observation.to_record()) !=
                self._capture_observation_sha256):
            raise ValueError("repose key pose differs from exhausted trial")
        if to_pose_stem not in self._preflight.repose_target_stems:
            raise ValueError("repose target has no eligible insertion grasp")
        key_observation.require_state_alignment(
            state_timestamp_s=start_q_acquisition_timestamp_s,
            maximum_skew_s=max_state_skew_s)
        verify_key_capture_artifacts(self._key_evidence_dir)
        if hashlib.sha256(
                (self._key_evidence_dir / "evidence_manifest.json")
                .read_bytes()).hexdigest() != self._key_evidence_manifest_sha256:
            raise ValueError("saved key capture changed after trial preflight")
        if (_digest(self.calibration.record) != self.session_sha256 or
                _digest(self.catalog) != self.catalog_sha256):
            raise ValueError("frozen session or endpoint catalogue changed")
        limits.validate()
        spec = end_effector_spec()
        if spec.is_parallel_gripper:
            if (retreat_goal_arm_q is None or
                    minimum_release_key_clearance_m is None):
                raise ValueError(
                    "Franka-gripper repose needs release and retreat planning")
            # The parallel gripper does not use Inspire/BODex reset seeds.
            # Reuse the same fresh-pose analytic pickup used by the ordinary
            # cylinder trial, then the common socket-aware held/place chain.
            from .original_pose_restoration import plan_original_pose_restoration
            result, _ = plan_original_pose_restoration(
                planner=planner, shared_root=self.shared_root, mode=self.mode,
                calibration=self.calibration, catalog=self.catalog,
                key_observation=key_observation,
                measured_start_q=np.asarray(live_start_q, dtype=np.float64),
                start_q_timestamp_s=start_q_acquisition_timestamp_s,
                max_state_skew_s=max_state_skew_s,
                target_pose_stem=to_pose_stem,
                target_xy_robot_m=release_xy_robot_m,
                release_height_cm=height_cm,
                max_pose_error_deg=max_pose_error_deg,
                minimum_rest_socket_clearance_m=(
                    minimum_rest_socket_clearance_m),
                minimum_board_edge_clearance_m=(
                    minimum_board_edge_clearance_m),
                minimum_release_key_clearance_m=(
                    minimum_release_key_clearance_m),
                retreat_goal_arm_q=np.asarray(
                    retreat_goal_arm_q, dtype=np.float64),
                limits=limits)
        else:
            result = preflight_v8_repose_transition(
                planner=planner, shared_root=self.shared_root, mode=self.mode,
                calibration=self.calibration,
                trial_scene=self._preflight.trial_scene,
                catalog=self.catalog,
                from_pose_stem=self._preflight.pose_class["stem"],
                to_pose_stem=to_pose_stem, height_cm=height_cm,
                release_xy_robot_m=release_xy_robot_m,
                live_start_q=live_start_q,
                observation_id=key_observation.capture_id,
                key_capture_timestamp_s=(
                    key_observation.selected_acquisition_timestamp_s),
                start_q_acquisition_timestamp_s=start_q_acquisition_timestamp_s,
                max_state_skew_s=max_state_skew_s,
                max_pose_error_deg=max_pose_error_deg,
                max_center_in_hand_drift_m=max_center_in_hand_drift_m,
                max_symmetry_axis_tilt_deg=max_symmetry_axis_tilt_deg,
                minimum_rest_socket_clearance_m=minimum_rest_socket_clearance_m,
                minimum_board_edge_clearance_m=minimum_board_edge_clearance_m,
                limits=limits, attempted_insertion=self.attempted_candidates,
                covered_scenes=(),
                attempted_reset_ids=tuple(sorted(
                    seed_id for row_height, row_target, seed_id in
                    self._same_capture_reset_rejects
                    if row_height == height_cm and row_target == to_pose_stem)),
                reset_candidate_root=reset_candidate_root,
                max_seed_attempts=max_seed_attempts,
                retreat_goal_arm_q=retreat_goal_arm_q,
                minimum_release_key_clearance_m=(
                    minimum_release_key_clearance_m),
                release_height_m=(
                    0.0 if self.mode.family == "cylinder" else None))
        if (result.observation_id != key_observation.capture_id or
                result.from_pose_stem != self._preflight.pose_class["stem"] or
                result.to_pose_stem != to_pose_stem or
                result.height_cm != height_cm):
            raise ValueError("directed reset result does not match the frozen trial")
        if result.status == "nominal_reset_preflight_pass_drop_unobserved" and (
                result.selected_seed is None or
                result.pickup_plan is None or
                result.held_plan is None or
                result.held_plan.status !=
                "sampled_held_path_pass_release_unplanned" or
                result.release_plan is None or
                result.release_plan.status !=
                "nominal_release_exit_path_pass_drop_unobserved"):
            raise ValueError("nominal reset pass lacks pickup/held/release paths")
        index = self._repose_index
        inputs = self.output_dir / "repose_inputs" / f"{index:04d}"
        inputs.mkdir(parents=True, exist_ok=False)
        key_pose_file = inputs / "key_pose_world.npy"
        state_file = inputs / "live_start_q.npy"
        np.save(key_pose_file, key_observation.pose_world)
        np.save(state_file, np.asarray(live_start_q, dtype=np.float64))
        limits_file = inputs / "limits.json"
        self._write_exclusive(limits_file, vars(limits).copy())
        output = self.output_dir / "repose_preflights" / f"{index:04d}"
        write_repose_preflight_artifacts(
            result=result, trial_scene=self._preflight.trial_scene,
            output_dir=output,
            source_files={
                "session": self.output_dir / "frozen_session_calibration.json",
                "catalog": self.output_dir / "endpoint_catalog.json",
                "key_pose_world": key_pose_file,
                "live_start_q": state_file,
                "limits": limits_file,
            })
        report_path = output / "report.json"
        if not report_path.is_file():
            raise ValueError("directed reset preflight artifact lacks its report")
        self._write_exclusive(output / "key_evidence_binding.json", {
            "schema": "precision_insertion_repose_key_binding_v1",
            "key_capture_id": key_observation.capture_id,
            "key_evidence_dir": str(self._key_evidence_dir),
            "key_evidence_manifest_sha256": self._key_evidence_manifest_sha256,
            "repose_report_sha256": hashlib.sha256(
                report_path.read_bytes()).hexdigest(),
            "session_calibration_sha256": self.session_sha256,
            "catalog_sha256": self.catalog_sha256,
            "robot_ready": False,
        })
        self._repose_index += 1
        self._repose_preflight = result
        self._repose_report_path = report_path
        for row in result.attempted_seeds:
            seed_id = row.get("seed_id")
            if isinstance(seed_id, str) and seed_id != (
                    None if result.selected_seed is None
                    else result.selected_seed.get("seed_id")):
                self._same_capture_reset_rejects.add(
                    (height_cm, to_pose_stem, seed_id))
        return result

    def begin_repose_attempt(
        self, *, attempt_id: str, started_at_s: float,
    ) -> AttemptRecord:
        """Open a separate observed reorientation attempt, without moving."""
        if (not isinstance(attempt_id, str) or
                not _SAFE_ID.fullmatch(attempt_id) or
                attempt_id in self._used_attempt_ids):
            raise ValueError("repose attempt ID must be new and file-safe")
        if (self._attempt is not None or self._repose_preflight is None or
                self._repose_report_path is None or
                self.current_decision().action !=
                "repose_execution_gate_required"):
            raise ValueError("no complete nominal reset release/exit preflight")
        if (not math.isfinite(float(started_at_s)) or
                float(started_at_s) < max(
                    self._capture_interval_end_s,
                    self._repose_preflight.start_q_acquisition_timestamp_s)):
            raise ValueError("repose cannot start before key/state acquisition")
        report_hash = self._verify_repose_preflight_binding()
        attempt = begin_attempt(
            attempt_id=attempt_id, mode=self.mode,
            session_record=self.calibration.record, candidate_id=None,
            tabletop_pose_stem=self._repose_preflight.from_pose_stem,
            xy_offset_socket_m=(0.0, 0.0), started_at_s=started_at_s)
        attempt_dir = self._new_attempt_dir(attempt_id)
        self._write_exclusive(attempt_dir / "repose_preflight_binding.json", {
            "schema": "precision_insertion_repose_attempt_binding_v1",
            "from_pose_stem": self._repose_preflight.from_pose_stem,
            "to_pose_stem": self._repose_preflight.to_pose_stem,
            "repose_report": str(self._repose_report_path),
            "repose_report_sha256": report_hash,
            "session_calibration_sha256": self.session_sha256,
            "robot_ready": False,
        })
        state_path = attempt.write_new(attempt_dir / "state_000.json")
        self._used_attempt_ids.add(attempt_id)
        self._attempt = attempt
        self._attempt_dir = attempt_dir
        self._save_episode_result(attempt, state_path)
        self._postlift_preflight = None
        self._postlift_report_path = None
        self._postlift_report_sha256 = None
        self._postlift_index = 0
        self._measured_lift_preflight = None
        self._measured_lift_report_path = None
        self._measured_lift_report_sha256 = None
        self._measured_lift_index = 0
        self._preinsert_checkpoint = None
        self._preinsert_report_path = None
        self._preinsert_report_sha256 = None
        self._preinsert_assessment_index = 0
        self._preinsert_frame_signatures.clear()
        self._preinsert_latest_exposure_s = -math.inf
        self._lift_checkpoint = None
        self._lift_report_path = None
        self._lift_report_sha256 = None
        self._lift_execution_path = None
        self._lift_execution_sha256 = None
        self._lift_assessment_index = 0
        self._lift_assessed_capture_ids.clear()
        self._attempt_index = 0
        self._retry_assessment_index = 0
        return deepcopy(attempt)

    def _verify_repose_preflight_binding(self) -> str:
        """Reject changed reset preflight or key capture before using it."""
        if (self._repose_preflight is None or
                self._repose_report_path is None or
                self._key_evidence_dir is None or
                self._key_evidence_manifest_sha256 is None):
            raise ValueError("repose lacks its frozen key/preflight evidence")
        report_path = self._repose_report_path.resolve()
        binding = json.loads((report_path.parent /
                              "key_evidence_binding.json").read_text(
                                  encoding="utf-8"))
        verify_key_capture_artifacts(self._key_evidence_dir)
        manifest_path = self._key_evidence_dir / "evidence_manifest.json"
        report_hash = hashlib.sha256(report_path.read_bytes()).hexdigest()
        if (binding.get("schema") !=
                "precision_insertion_repose_key_binding_v1" or
                binding.get("key_capture_id") !=
                self._repose_preflight.observation_id or
                binding.get("key_evidence_dir") !=
                str(self._key_evidence_dir) or
                binding.get("key_evidence_manifest_sha256") !=
                self._key_evidence_manifest_sha256 or
                hashlib.sha256(manifest_path.read_bytes()).hexdigest() !=
                self._key_evidence_manifest_sha256 or
                binding.get("repose_report_sha256") != report_hash or
                binding.get("session_calibration_sha256") !=
                self.session_sha256 or
                binding.get("catalog_sha256") != self.catalog_sha256 or
                _digest(self.calibration.record) != self.session_sha256 or
                _digest(self.catalog) != self.catalog_sha256):
            raise ValueError("frozen repose preflight/key evidence changed")
        return report_hash

    def begin_selected_attempt(
        self, *, attempt_id: str, started_at_s: float,
    ) -> AttemptRecord:
        """Start an evidence record, not an execution command."""
        if (not isinstance(attempt_id, str) or
                not _SAFE_ID.fullmatch(attempt_id) or
                attempt_id in self._used_attempt_ids):
            raise ValueError("attempt ID must be new and file-safe")
        if (self._attempt is not None or self._preflight is None or
                self._preflight_report_path is None or
                self.current_decision().action != "execution_gate_required"):
            raise ValueError("no uniquely selected, passing trial preflight")
        verified = self.verify_current_preflight_evidence()
        if (not math.isfinite(float(started_at_s)) or
                float(started_at_s) < max(
                    self._capture_interval_end_s,
                    self._preflight.start_q_acquisition_timestamp_s)):
            raise ValueError("physical attempt cannot start before key/state acquisition")
        key = self._preflight.selected_candidate_key
        assert key is not None
        pending_xy = self._pending_next_trial_xy
        correction = (0.0, 0.0)
        applied_xy = False
        if pending_xy is not None:
            source = Path(pending_xy["diagnostic_report_path"]).resolve()
            if (pending_xy["session_calibration_sha256"] != self.session_sha256 or
                    pending_xy["catalog_sha256"] != self.catalog_sha256 or
                    not source.is_file() or
                    hashlib.sha256(source.read_bytes()).hexdigest() !=
                    pending_xy["diagnostic_report_sha256"]):
                raise ValueError("next-trial XY source changed before new pickup")
            if (pending_xy["candidate_id"] == "/".join(key) and
                    pending_xy["tabletop_pose_stem"] ==
                    self._preflight.pose_class["stem"]):
                correction = tuple(
                    pending_xy["next_wrist_correction_socket_m"])
                applied_xy = True
        if (isinstance(self._preflight, TrialPreflight) and
                self._preflight.wrist_correction_socket_m != correction):
            raise ValueError("trial preflight used another wrist correction")
        attempt = begin_attempt(
            attempt_id=attempt_id, mode=self.mode,
            session_record=self.calibration.record, candidate_id="/".join(key),
            tabletop_pose_stem=self._preflight.pose_class["stem"],
            xy_offset_socket_m=(0.0, 0.0), started_at_s=started_at_s,
            wrist_correction_socket_m=correction)
        attempt_dir = self._new_attempt_dir(attempt_id)
        self._pending_next_trial_xy = None
        self._write_exclusive(attempt_dir / "preflight_binding.json", {
            "schema": "precision_insertion_attempt_preflight_binding_v1",
            "candidate_id": "/".join(key),
            "key_capture_id": self._preflight.key_observation_id,
            "preflight_report": str(self._preflight_report_path),
            "preflight_report_sha256": verified["report_sha256"],
            "key_evidence_binding_sha256": verified["binding_sha256"],
            "measured_start_state_sha256": (
                verified["measured_start_state_sha256"]),
            "session_calibration_sha256": self.session_sha256,
            "next_trial_xy_source": (
                None if not applied_xy else
                pending_xy["diagnostic_report_path"]),
            "next_trial_xy_source_sha256": (
                None if not applied_xy else
                pending_xy["diagnostic_report_sha256"]),
            "wrist_correction_socket_m": list(correction),
            "cylinder_yaw_gauge_socket_rad": float(
                getattr(self._preflight,
                        "cylinder_yaw_gauge_socket_rad", 0.0)),
            "selected_insertion_T_key_hand": (
                None if getattr(
                    self._preflight, "selected_insertion_T_key_hand", None
                ) is None else
                self._preflight.selected_insertion_T_key_hand.tolist()),
            "robot_ready": False,
        })
        state_path = attempt.write_new(attempt_dir / "state_000.json")
        self._used_attempt_ids.add(attempt_id)
        self._attempt = attempt
        self._attempt_dir = attempt_dir
        self._save_episode_result(attempt, state_path)
        self._postlift_preflight = None
        self._postlift_report_path = None
        self._postlift_report_sha256 = None
        self._postlift_index = 0
        self._measured_lift_preflight = None
        self._measured_lift_report_path = None
        self._measured_lift_report_sha256 = None
        self._measured_lift_index = 0
        self._preinsert_checkpoint = None
        self._preinsert_report_path = None
        self._preinsert_report_sha256 = None
        self._preinsert_assessment_index = 0
        self._preinsert_frame_signatures.clear()
        self._preinsert_latest_exposure_s = -math.inf
        self._lift_checkpoint = None
        self._lift_report_path = None
        self._lift_report_sha256 = None
        self._lift_execution_path = None
        self._lift_execution_sha256 = None
        self._lift_assessment_index = 0
        self._lift_assessed_capture_ids.clear()
        self._attempt_index = 0
        self._retry_assessment_index = 0
        return deepcopy(attempt)

    def _record(self, mutation) -> AttemptRecord:
        if self._attempt is None or self._attempt_dir is None:
            raise ValueError("no active attempt to receive an observation")
        if self._attempt.labels["insertion_success"] is True:
            raise ValueError("successful insertion ended this session")
        updated = deepcopy(self._attempt)
        mutation(updated)
        index = self._attempt_index + 1
        state_path = updated.write_new(
            self._attempt_dir / f"state_{index:03d}.json")
        self._attempt = updated
        self._attempt_index = index
        self._save_episode_result(updated, state_path)
        if updated.events and updated.candidate_id is not None:
            self._attempted.add(tuple(updated.candidate_id.split("/")))
        return deepcopy(updated)

    def _read_lift_execution(self, path: Path) -> tuple[Path, bytes, float]:
        if self._attempt is None:
            raise ValueError("lift needs an active physical attempt")
        lift_file = Path(path).expanduser().resolve()
        lift_bytes = lift_file.read_bytes()
        execution = json.loads(lift_bytes)
        if not isinstance(execution, dict):
            raise ValueError("lift execution log must be a JSON object")
        try:
            completed = float(execution.get("completed_at_s", float("nan")))
        except (TypeError, ValueError) as exc:
            raise ValueError("lift completion time is invalid") from exc
        if (execution.get("schema") !=
                "precision_insertion_lift_execution_v1" or
                execution.get("attempt_id") != self._attempt.attempt_id or
                execution.get("candidate_id") != self._attempt.candidate_id or
                execution.get("trajectory_complete") is not True or
                execution.get("force_abort") is not False or
                not math.isfinite(completed) or
                completed <= self._attempt.started_at_s):
            raise ValueError("lift needs a completed non-aborted execution log")
        return lift_file, lift_bytes, completed

    def _save_lift_assessment(
        self, *, result: LiftCheckpoint, lift_file: Path,
        lift_bytes: bytes, completed: float,
    ) -> LiftCheckpoint:
        if (self._attempt is None or self._attempt_dir is None or
                result.attempt_id != self._attempt.attempt_id or
                result.candidate_id != self._attempt.candidate_id or
                result.lift_completed_at_s != completed):
            raise ValueError("lift checkpoint does not match this physical attempt")
        output = (self._attempt_dir / "lift_assessments" /
                  f"{self._lift_assessment_index:03d}")
        write_lift_checkpoint(result, output)
        report_path = output / "report.json"
        verify_lift_checkpoint(report_path)
        self._write_exclusive(output / "execution_binding.json", {
            "schema": "precision_insertion_lift_execution_binding_v1",
            "lift_execution_log": str(lift_file),
            "lift_execution_log_sha256": hashlib.sha256(
                lift_bytes).hexdigest(),
            "lift_checkpoint_report_sha256": hashlib.sha256(
                report_path.read_bytes()).hexdigest(),
            "session_calibration_sha256": self.session_sha256,
            "catalog_sha256": self.catalog_sha256,
            "robot_ready": False,
        })
        self._lift_assessment_index += 1
        self._lift_assessed_capture_ids.add(result.after_capture_id)
        if result.grasp_success is not None:
            self._lift_checkpoint = result
            self._lift_report_path = report_path
            self._lift_report_sha256 = hashlib.sha256(
                report_path.read_bytes()).hexdigest()
            self._lift_execution_path = lift_file
            self._lift_execution_sha256 = hashlib.sha256(
                lift_bytes).hexdigest()
            refs = {
                "vlm_observation": str(report_path),
                ("raw_lift_visual" if result.evidence_kind == "raw_visual"
                 else "key_wrist_check"): str(report_path),
                "lift_execution": str(lift_file),
            }
            self.observe_stage(
                "grasp_success", result.grasp_success,
                timestamp_s=completed, evidence_refs=refs)
        return result

    def prepare_measured_lift_chain(
        self, *, planner, pickup_execution_log: Path,
        joint_sample: LiveRobotState, bounds: SurfaceDeviationBounds | None,
        limits: PathAuditLimits,
        max_arm_hand_skew_s: float,
        max_hand_command_error_raw: float,
        max_arm_velocity_rad_s: float,
        axial_waypoint_step_m: float,
    ):
        """Save one full-chain replan from measured squeeze, without motion.

        A passing result remains a geometric hypothesis until a commissioned
        held-lift controller executes it and cameras assess the key after lift.
        """
        from .measured_lift_preflight import (
            plan_measured_lift_chain, verify_measured_lift_chain,
            write_measured_lift_chain,
        )

        if (self._attempt_dir is None or
                (self._measured_lift_preflight is not None and
                 self._measured_lift_preflight.status in {
                     "sampled_measured_chain_pass",
                     "measured_nominal_lift_pass"})):
            raise ValueError("measured lift is absent or already preflighted")
        result = plan_measured_lift_chain(
            runner=self, planner=planner,
            pickup_execution_log=pickup_execution_log,
            joint_sample=joint_sample, bounds=bounds, limits=limits,
            max_arm_hand_skew_s=max_arm_hand_skew_s,
            max_hand_command_error_raw=max_hand_command_error_raw,
            max_arm_velocity_rad_s=max_arm_velocity_rad_s,
            axial_waypoint_step_m=axial_waypoint_step_m)
        output = (self._attempt_dir / "measured_lift_preflights" /
                  f"{self._measured_lift_index:03d}")
        write_measured_lift_chain(result, output)
        report = output / "report.json"
        verify_measured_lift_chain(report, expected=result)
        self._measured_lift_preflight = result
        self._measured_lift_report_path = report
        self._measured_lift_report_sha256 = hashlib.sha256(
            report.read_bytes()).hexdigest()
        self._measured_lift_index += 1
        return result

    def prepare_observed_lift_label(
        self, *, planner, after_observation: KeyPoseObservation,
        after_key_evidence_dir: Path, joint_sample: LiveRobotState,
        backend: ImageVLM, lift_execution_log_path: Path,
        decision_timestamp_s: float, max_state_skew_s: float,
        max_phase_skew_s: float,
        min_center_rise_m: float, max_arm_hand_skew_s: float,
        max_hand_command_error_raw: float, max_arm_velocity_rad_s: float,
        minimum_visual_views: int = 2,
    ) -> LiftCheckpoint:
        """Persist paired lift VLM evidence and record only a decisive label.

        The execution log supplies the physical completion time; its content
        remains an external controller assertion. Unknown visual/pose
        evidence is saved but leaves the attempt unlabelled for re-observation.
        """
        if (self.current_decision().action != "await_lift_observation" or
                self._attempt is None or self._attempt_dir is None or
                self._preflight is None or self._key_evidence_dir is None or
                after_observation.capture_id in self._lift_assessed_capture_ids):
            raise ValueError("lift assessment needs a new held-key capture for this attempt")
        lift_file, lift_bytes, completed = self._read_lift_execution(
            lift_execution_log_path)
        prior = self.postlift_candidate_pose_prior(
            planner=planner, joint_sample=joint_sample,
            max_arm_hand_skew_s=max_arm_hand_skew_s,
            max_hand_command_error_raw=max_hand_command_error_raw,
            max_arm_velocity_rad_s=max_arm_velocity_rad_s)
        result = assess_lift_checkpoint(
            mode=self.mode, shared_root=self.shared_root,
            calibration=self.calibration,
            attempt_id=self._attempt.attempt_id,
            candidate_id=self._attempt.candidate_id,
            attempt_started_at_s=self._attempt.started_at_s,
            lift_completed_at_s=completed,
            decision_timestamp_s=decision_timestamp_s,
            before_capture_id=self._preflight.key_observation_id,
            before_pose_world=self._preflight.key_pose_world,
            before_bundle=self._key_evidence_dir,
            after_observation=after_observation,
            after_bundle=after_key_evidence_dir,
            joint_sample=joint_sample,
            expected_candidate_prior_world=prior,
            backend=backend, max_state_skew_s=max_state_skew_s,
            max_phase_skew_s=max_phase_skew_s,
            min_center_rise_m=min_center_rise_m,
            max_arm_hand_skew_s=max_arm_hand_skew_s,
            max_hand_command_error_raw=max_hand_command_error_raw,
            max_arm_velocity_rad_s=max_arm_velocity_rad_s,
            minimum_visual_views=minimum_visual_views)
        return self._save_lift_assessment(
            result=result, lift_file=lift_file,
            lift_bytes=lift_bytes, completed=completed)

    def prepare_raw_lift_label(
        self, *, after_raw_evidence_dir: Path,
        joint_sample: LiveRobotState, backend: ImageVLM,
        lift_execution_log_path: Path, decision_timestamp_s: float,
        max_phase_skew_s: float,
        max_arm_hand_skew_s: float, max_hand_command_error_raw: float,
        max_arm_velocity_rad_s: float,
        minimum_visual_views: int = 2,
        label_mode: str = "evidence_fused",
        manual_annotation: dict | None = None,
    ) -> LiftCheckpoint:
        """Observe visible held/miss/slip without requiring post-lift FoundPose.

        A raw visual success unlocks *relation calibration review*, not a
        nominal BODex transfer. The existing transfer planner still needs an
        independently bounded key–hand relation.
        """
        if (self.current_decision().action != "await_lift_observation" or
                self._attempt is None or self._attempt_dir is None or
                self._preflight is None or self._key_evidence_dir is None):
            raise ValueError("raw lift needs an active selected grasp attempt")
        after_root = Path(after_raw_evidence_dir).expanduser().resolve()
        after = verify_raw_camera_capture(after_root, phase="after_lift")
        if (after["capture_id"] in self._lift_assessed_capture_ids or
                after["capture_id"] == self._preflight.key_observation_id):
            raise ValueError("raw lift needs a new post-attempt camera capture")
        lift_file, lift_bytes, completed = self._read_lift_execution(
            lift_execution_log_path)
        result = assess_raw_lift_checkpoint(
            mode=self.mode, attempt_id=self._attempt.attempt_id,
            candidate_id=self._attempt.candidate_id,
            attempt_started_at_s=self._attempt.started_at_s,
            lift_completed_at_s=completed,
            decision_timestamp_s=decision_timestamp_s,
            before_capture_id=self._preflight.key_observation_id,
            before_bundle=self._key_evidence_dir, after_bundle=after_root,
            joint_sample=joint_sample, backend=backend,
            max_phase_skew_s=max_phase_skew_s,
            max_arm_hand_skew_s=max_arm_hand_skew_s,
            max_hand_command_error_raw=max_hand_command_error_raw,
            max_arm_velocity_rad_s=max_arm_velocity_rad_s,
            minimum_visual_views=minimum_visual_views,
            label_mode=label_mode,
            manual_annotation=manual_annotation,
            calibration=self.calibration.record,
            robot_urdf=AssetPaths(self.shared_root, self.mode).robot_urdf)
        return self._save_lift_assessment(
            result=result, lift_file=lift_file,
            lift_bytes=lift_bytes, completed=completed)

    def postlift_candidate_pose_prior(
        self, *, planner, joint_sample: LiveRobotState,
        max_arm_hand_skew_s: float, max_hand_command_error_raw: float,
        max_arm_velocity_rad_s: float,
    ) -> np.ndarray:
        """Provide a loose first-lift FoundPose prior from measured wrist + v8.

        This is a search prior, never an achieved hand/key relation. The
        separately admitted post-lift image must replace it before transfer.
        """
        if (self._attempt is None or self._preflight is None or
                self._preflight.selected_candidate_key is None or
                self._attempt.candidate_id !=
                "/".join(self._preflight.selected_candidate_key) or
                self._attempt.failure_code is not None or
                self._attempt.labels["grasp_success"] is False or
                self._attempt.labels["preinsert_reached"] is not None or
                self.current_decision().action not in {
                    "await_lift_observation",
                    "postlift_observed_preflight_required",
                    "held_relation_evidence_required"}):
            raise ValueError("candidate pose prior needs an active selected lift")
        if not isinstance(joint_sample, LiveRobotState):
            raise TypeError("post-lift prior needs measured robot feedback")
        joint_sample.validate(
            max_arm_hand_skew_s=max_arm_hand_skew_s,
            max_hand_command_error_raw=max_hand_command_error_raw,
            max_arm_velocity_rad_s=max_arm_velocity_rad_s)
        earliest = (self._attempt.events[-1]["timestamp_s"]
                    if self._attempt.events else self._attempt.started_at_s)
        if joint_sample.sample_timestamp_s <= max(
                earliest, self._capture_interval_end_s):
            raise ValueError("candidate pose prior predates this physical attempt")
        if (_digest(self.calibration.record) != self.session_sha256 or
                _digest(self.catalog) != self.catalog_sha256):
            raise ValueError("frozen session or endpoint catalogue changed")
        selected = select_pose_candidates(
            self.catalog, expected_mode=self.mode,
            tabletop_pose_stem=self._attempt.tabletop_pose_stem)
        matches = [row for row in selected["candidates"]
                   if tuple(row["key"]) ==
                   self._preflight.selected_candidate_key]
        if selected["status"] != "candidates_available" or len(matches) != 1:
            raise ValueError("selected v8 grasp is no longer endpoint-eligible")
        candidate_dir = Path(matches[0]["candidate_dir"]).expanduser().resolve()
        nominal = validate_se3(np.load(
            candidate_dir / "wrist_se3.npy", allow_pickle=False),
            name="selected candidate T_key_hand")
        wrist = validate_se3(planner.fk_wrist(joint_sample.full_q),
                             name="measured post-lift wrist FK")
        c2r = validate_se3(self.calibration.record.get("c2r"),
                           name="session C2R")
        return validate_se3(c2r @ wrist @ np.linalg.inv(nominal),
                            name="first post-lift candidate pose prior")

    def prepare_postlift_transfer(
        self, *, planner, key_observation: KeyPoseObservation,
        key_evidence_dir: Path, joint_sample: LiveRobotState,
        max_state_skew_s: float, max_arm_hand_skew_s: float,
        max_hand_command_error_raw: float, max_arm_velocity_rad_s: float,
        max_grasp_translation_drift_m: float,
        max_grasp_rotation_drift_deg: float,
        limits: PathAuditLimits, axial_waypoint_step_m: float,
    ) -> PostLiftPreflight:
        """Bind an observed post-lift key/hand relation to a fresh path plan.

        Saves both rejected and passing plans. No command is sent and a pass
        never labels pre-insertion arrival; that still needs observation.
        """
        if ((self._postlift_preflight is not None and
             self._postlift_preflight.status ==
             "sampled_postlift_preflight_pass") or
                self.current_decision().action not in {
                    "postlift_observed_preflight_required",
                    "held_relation_evidence_required"} or
                self._attempt_dir is None or
                self._attempt is None or self._preflight is None or
                not isinstance(key_observation, KeyPoseObservation) or
                not isinstance(joint_sample, LiveRobotState) or
                key_observation.phase != "held_postlift"):
            raise ValueError("post-lift replan needs one first held-key observation")
        if (self._lift_report_path is None or
                not self._lift_report_path.is_file() or
                self._lift_report_sha256 is None or
                hashlib.sha256(
                    self._lift_report_path.read_bytes()).hexdigest() !=
                self._lift_report_sha256):
            raise ValueError("post-lift replan needs unchanged lift evidence")
        if isinstance(self._lift_checkpoint, LiftCheckpoint):
            verify_lift_checkpoint(self._lift_report_path)
        if self._postlift_preflight is not None and (
                key_observation.selected_acquisition_timestamp_s <=
                self._postlift_preflight.key_capture_timestamp_s or
                key_observation.capture_id ==
                self._postlift_preflight.key_observation_id):
            raise ValueError("post-lift re-observation must use newer frames")
        evidence_dir = Path(key_evidence_dir).expanduser().resolve()
        manifest = verify_key_capture_artifacts(evidence_dir)
        saved = json.loads((evidence_dir / "key_observation.json")
                           .read_text(encoding="utf-8"))
        if (saved != key_observation.to_record() or
                manifest["capture_id"] != key_observation.capture_id or
                manifest["request_id"] != key_observation.request_id or
                key_observation.acquisition_interval_s[0] <=
                self._attempt.events[-1]["timestamp_s"] or
                key_observation.capture_id == self._capture_id):
            raise ValueError("first held-key frames are stale or unbound")
        key_observation.require_state_alignment(
            state_timestamp_s=joint_sample.sample_timestamp_s,
            maximum_skew_s=max_state_skew_s)
        prior = key_observation.consistency.get("held_pose_prior")
        if (not isinstance(prior, dict) or
                prior.get("source") !=
                "measured_wrist_plus_candidate_grasp" or
                prior.get("timestamp_s") != joint_sample.sample_timestamp_s):
            raise ValueError("held-key admission lacks the selected candidate prior")
        expected_prior = self.postlift_candidate_pose_prior(
            planner=planner, joint_sample=joint_sample,
            max_arm_hand_skew_s=max_arm_hand_skew_s,
            max_hand_command_error_raw=max_hand_command_error_raw,
            max_arm_velocity_rad_s=max_arm_velocity_rad_s)
        if not np.allclose(validate_se3(
                prior.get("pose_world"), name="saved post-lift prior"),
                expected_prior, atol=1e-8, rtol=0):
            raise ValueError("held-key admission prior differs from selected v8 grasp")
        result = plan_postlift_observed_transfer(
            planner=planner, trial=self._preflight, attempt=self._attempt,
            calibration=self.calibration, catalog=self.catalog,
            mode=self.mode, shared_root=self.shared_root,
            key_pose_world=key_observation.pose_world,
            key_observation_id=key_observation.capture_id,
            key_capture_timestamp_s=(
                key_observation.selected_acquisition_timestamp_s),
            key_pose_source="multiview_foundpose", joint_sample=joint_sample,
            max_state_skew_s=max_state_skew_s,
            max_arm_hand_skew_s=max_arm_hand_skew_s,
            max_hand_command_error_raw=max_hand_command_error_raw,
            max_arm_velocity_rad_s=max_arm_velocity_rad_s,
            max_grasp_translation_drift_m=max_grasp_translation_drift_m,
            max_grasp_rotation_drift_deg=max_grasp_rotation_drift_deg,
            limits=limits, axial_waypoint_step_m=axial_waypoint_step_m)
        output = (self._attempt_dir / "postlift_preflights" /
                  f"{self._postlift_index:03d}")
        write_postlift_preflight(result, output)
        report = output / "report.json"
        self._write_exclusive(output / "key_evidence_binding.json", {
            "schema": "precision_insertion_postlift_key_binding_v1",
            "key_capture_id": key_observation.capture_id,
            "key_evidence_dir": str(evidence_dir),
            "key_evidence_manifest_sha256": hashlib.sha256(
                (evidence_dir / "evidence_manifest.json").read_bytes()).hexdigest(),
            "key_observation_sha256": hashlib.sha256(
                (evidence_dir / "key_observation.json").read_bytes()).hexdigest(),
            "postlift_report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
            "session_calibration_sha256": self.session_sha256,
            "catalog_sha256": self.catalog_sha256,
            "robot_ready": False,
        })
        self._postlift_preflight = result
        self._postlift_report_path = report
        self._postlift_report_sha256 = hashlib.sha256(report.read_bytes()).hexdigest()
        self._postlift_index += 1
        return result

    def prepare_bounded_postlift_transfer(
        self, *, planner, physical_calibration_path: Path,
        joint_sample: LiveRobotState, bounds: SurfaceDeviationBounds,
        max_state_age_s: float, max_arm_hand_skew_s: float,
        max_hand_command_error_raw: float, max_arm_velocity_rad_s: float,
        max_postlift_arm_drift_rad: float,
        max_postlift_hand_drift_raw: float,
        max_calibration_hand_excess_rad: float,
        limits: PathAuditLimits, axial_waypoint_step_m: float,
    ) -> BoundedPostLiftPreflight:
        """Replan with an independently calibrated grasp when the key is hidden.

        This is a sampled geometry preflight. It does not authorize transfer;
        physical calibration authenticity, future bounds and the external
        controller must be commissioned separately.
        """
        if (self.current_decision().action !=
                "held_relation_evidence_required" or
                self._attempt is None or self._attempt_dir is None or
                self._preflight is None or
                not isinstance(self._lift_checkpoint, LiftCheckpoint) or
                self._lift_checkpoint.evidence_kind != "raw_visual" or
                self._lift_checkpoint.grasp_success is not True or
                self._lift_report_path is None or
                self._lift_report_sha256 is None or
                not self._lift_report_path.is_file() or
                hashlib.sha256(self._lift_report_path.read_bytes()).hexdigest()
                != self._lift_report_sha256):
            raise ValueError("bounded post-lift plan needs this raw lift checkpoint")
        result = plan_bounded_postlift_transfer(
            planner=planner, trial=self._preflight, attempt=self._attempt,
            calibration=self.calibration, catalog=self.catalog,
            mode=self.mode, shared_root=self.shared_root,
            raw_lift=self._lift_checkpoint,
            raw_lift_report_path=self._lift_report_path,
            physical_calibration_path=physical_calibration_path,
            joint_sample=joint_sample, bounds=bounds,
            max_state_age_s=max_state_age_s,
            max_arm_hand_skew_s=max_arm_hand_skew_s,
            max_hand_command_error_raw=max_hand_command_error_raw,
            max_arm_velocity_rad_s=max_arm_velocity_rad_s,
            max_postlift_arm_drift_rad=max_postlift_arm_drift_rad,
            max_postlift_hand_drift_raw=max_postlift_hand_drift_raw,
            max_calibration_hand_excess_rad=
            max_calibration_hand_excess_rad,
            limits=limits, axial_waypoint_step_m=axial_waypoint_step_m)
        output = (self._attempt_dir / "postlift_preflights" /
                  f"{self._postlift_index:03d}")
        write_bounded_postlift_preflight(result, output)
        report = output / "report.json"
        selected = select_pose_candidates(
            self.catalog, expected_mode=self.mode,
            tabletop_pose_stem=self._attempt.tabletop_pose_stem)
        matches = [row for row in selected["candidates"]
                   if tuple(row["key"]) == result.candidate_key]
        if len(matches) != 1:
            raise ValueError("selected bounded grasp is no longer in the catalogue")
        verify_bounded_postlift_preflight(
            report, mode=self.mode, shared_root=self.shared_root,
            candidate_dir=matches[0]["candidate_dir"])
        self._write_exclusive(output / "physical_relation_binding.json", {
            "schema": "precision_insertion_bounded_relation_binding_v1",
            "physical_calibration_path": str(result.relation.calibration_path),
            "physical_calibration_sha256": (
                result.relation.calibration_sha256),
            "raw_lift_checkpoint_path": str(result.lift_checkpoint_path),
            "raw_lift_checkpoint_sha256": result.lift_checkpoint_sha256,
            "postlift_report_sha256": hashlib.sha256(
                report.read_bytes()).hexdigest(),
            "session_calibration_sha256": self.session_sha256,
            "catalog_sha256": self.catalog_sha256,
            "robot_ready": False,
        })
        self._postlift_preflight = result
        self._postlift_report_path = report
        self._postlift_report_sha256 = hashlib.sha256(
            report.read_bytes()).hexdigest()
        self._postlift_index += 1
        return result

    def prepare_nominal_postlift_transfer(
        self, *, planner, joint_sample: LiveRobotState,
        max_arm_hand_skew_s: float,
        max_hand_command_error_raw: float, max_arm_velocity_rad_s: float,
        limits: PathAuditLimits, axial_waypoint_step_m: float,
    ) -> NominalPostLiftPreflight:
        """Explicit v8 relation hypothesis for repeatable-bias experiments.

        This does not turn the raw lift label into an observed 6D key pose.
        Fresh measured joints, exact endpoint and sampled transfer/axial
        planning are still required; the true squeezed relation is unknown.
        """
        if (self.mode.family != "cylinder" or
                self.current_decision().action !=
                "held_relation_evidence_required" or
                self._attempt is None or self._attempt_dir is None or
                self._preflight is None or
                not isinstance(self._lift_checkpoint, LiftCheckpoint) or
                self._lift_checkpoint.evidence_kind != "raw_visual" or
                self._lift_checkpoint.grasp_success is not True or
                self._lift_report_path is None or
                self._lift_report_sha256 is None or
                not self._lift_report_path.is_file() or
                hashlib.sha256(self._lift_report_path.read_bytes()).hexdigest()
                != self._lift_report_sha256):
            raise ValueError("nominal post-lift plan needs this raw lift checkpoint")
        result = plan_nominal_postlift_transfer(
            planner=planner, trial=self._preflight, attempt=self._attempt,
            calibration=self.calibration, catalog=self.catalog,
            mode=self.mode, shared_root=self.shared_root,
            raw_lift=self._lift_checkpoint,
            raw_lift_report_path=self._lift_report_path,
            joint_sample=joint_sample,
            max_arm_hand_skew_s=max_arm_hand_skew_s,
            max_hand_command_error_raw=max_hand_command_error_raw,
            max_arm_velocity_rad_s=max_arm_velocity_rad_s,
            limits=limits, axial_waypoint_step_m=axial_waypoint_step_m)
        output = (self._attempt_dir / "postlift_preflights" /
                  f"{self._postlift_index:03d}")
        write_nominal_postlift_preflight(result, output)
        report = output / "report.json"
        candidate_dir = (AssetPaths(self.shared_root, self.mode).candidate_dir /
                         Path(*result.candidate_key))
        verify_nominal_postlift_preflight(
            report, mode=self.mode, shared_root=self.shared_root,
            candidate_dir=candidate_dir)
        self._postlift_preflight = result
        self._postlift_report_path = report
        self._postlift_report_sha256 = hashlib.sha256(report.read_bytes()).hexdigest()
        self._postlift_index += 1
        return result

    def prepare_observed_preinsert_label(
        self, *, raw_bundle: Path, transfer_execution_path: Path,
        joint_sample: LiveRobotState, backend: ImageVLM,
        max_capture_skew_s: float, max_joint_frame_skew_s: float,
        max_arm_hand_skew_s: float,
        max_hand_command_error_raw: float,
        max_arm_velocity_rad_s: float,
        renderer_factory=None, robot_loader=None,
        label_mode: str = "evidence_fused",
        manual_annotation: dict | None = None,
        allow_held_misalignment: bool = False,
        render_audit_overlay: bool = True,
        live_capture: RawCameraCapture | None = None,
        after_lift_live_capture: RawCameraCapture | None = None,
    ) -> PreinsertCheckpoint:
        """Save an observed arrival assessment; never command the transfer.

        A positive checkpoint is required by ``observe_stage`` before an
        insertion attempt can carry ``preinsert_reached=True``. It remains an
        external-evidence result, not a commissioned motion or contact gate.
        """
        if (self._attempt is None or self._attempt_dir is None or
                self._attempt.labels["grasp_success"] is not True or
                not isinstance(self._lift_checkpoint, LiftCheckpoint) or
                self._lift_checkpoint.evidence_kind != "raw_visual" or
                self._lift_checkpoint.grasp_success is not True or
                self._lift_checkpoint.attempt_id != self._attempt.attempt_id or
                self._lift_report_path is None or
                self._lift_report_sha256 is None or
                hashlib.sha256(self._lift_report_path.read_bytes()).hexdigest()
                != self._lift_report_sha256 or
                self._attempt.labels["preinsert_reached"] is not None or
                self._postlift_preflight is None or
                self._postlift_report_path is None or
                self._postlift_report_sha256 is None or
                self._postlift_preflight.status !=
                "sampled_postlift_preflight_pass" or
                not self._postlift_report_path.is_file() or
                hashlib.sha256(self._postlift_report_path.read_bytes()).hexdigest()
                != self._postlift_report_sha256 or
                _digest(self.calibration.record) != self.session_sha256):
            raise ValueError("preinsert assessment needs the same passing post-lift plan")
        raw_root = Path(raw_bundle).expanduser().resolve()
        raw_capture = verify_raw_camera_capture(raw_root, phase="preinsert")
        rows = raw_capture["frame_evidence"]
        signature = tuple(sorted((serial, row["frame_id"],
                                  row["image_sha256"])
                                 for serial, row in rows.items()))
        first_exposure = min(row["timestamp_s"] - row["max_error_s"]
                             for row in rows.values())
        last_exposure = max(row["timestamp_s"] + row["max_error_s"]
                            for row in rows.values())
        if (signature in self._preinsert_frame_signatures or
                first_exposure <= self._preinsert_latest_exposure_s):
            raise ValueError("preinsert reassessment needs newer camera exposures")
        kwargs = {}
        if renderer_factory is not None:
            kwargs["renderer_factory"] = renderer_factory
        if robot_loader is not None:
            kwargs["robot_loader"] = robot_loader
        result = assess_preinsert_checkpoint(
            attempt=self._attempt, postlift=self._postlift_preflight,
            postlift_report_path=self._postlift_report_path,
            calibration=self.calibration, shared_root=self.shared_root,
            mode=self.mode, raw_bundle=raw_root,
            after_lift_raw_bundle=self._lift_checkpoint.after_bundle,
            transfer_execution_path=transfer_execution_path,
            joint_sample=joint_sample, backend=backend,
            max_capture_skew_s=max_capture_skew_s,
            max_joint_frame_skew_s=max_joint_frame_skew_s,
            max_arm_hand_skew_s=max_arm_hand_skew_s,
            max_hand_command_error_raw=max_hand_command_error_raw,
            max_arm_velocity_rad_s=max_arm_velocity_rad_s,
            label_mode=label_mode,
            manual_annotation=manual_annotation,
            allow_held_misalignment=allow_held_misalignment,
            render_audit_overlay=render_audit_overlay,
            lift_checkpoint_report_path=self._lift_report_path,
            live_capture=live_capture,
            after_lift_live_capture=after_lift_live_capture,
            **kwargs)
        output = (self._attempt_dir / "preinsert_assessments" /
                  f"{self._preinsert_assessment_index:03d}")
        report_path = write_preinsert_checkpoint(result, output)
        verify_preinsert_checkpoint(report_path)
        self._preinsert_checkpoint = result
        self._preinsert_report_path = report_path
        self._preinsert_report_sha256 = hashlib.sha256(
            report_path.read_bytes()).hexdigest()
        self._preinsert_assessment_index += 1
        self._preinsert_frame_signatures.add(signature)
        self._preinsert_latest_exposure_s = last_exposure
        return result

    def prepare_guarded_axial_handoff(
        self, *, measured_start: LiveRobotState,
        decision_timestamp_s: float,
    ) -> Path:
        """Bind the observed hold to its saved 20 mm plan; do not move motors."""
        if (self.current_decision().action !=
                "await_guarded_insertion_and_observation" or
                self._attempt is None or self._attempt_dir is None or
                self._attempt.labels["grasp_success"] is not True or
                self._attempt.labels["preinsert_reached"] is not True or
                self._attempt.labels["insertion_success"] is not None or
                self._postlift_report_path is None or
                self._preinsert_report_path is None or
                self._postlift_report_sha256 != hashlib.sha256(
                    self._postlift_report_path.read_bytes()).hexdigest() or
                self._preinsert_report_sha256 != hashlib.sha256(
                    self._preinsert_report_path.read_bytes()).hexdigest()):
            raise ValueError("guarded axial handoff needs the observed hold")
        arrival = [event for event in self._attempt.events
                   if event["stage"] == "preinsert_reached" and
                   event["value"] is True]
        if (len(arrival) != 1 or
                arrival[0]["evidence_refs"].get("preinsert_checkpoint") !=
                str(self._preinsert_report_path)):
            raise ValueError("observed hold does not use this preinsert checkpoint")
        output = (self._attempt_dir / "guarded_axial_handoffs" /
                  f"{self._guarded_axial_index:03d}")
        report = write_guarded_axial_handoff(
            postlift_report_path=self._postlift_report_path,
            preinsert_report_path=self._preinsert_report_path,
            mode=self.mode, attempt_id=self._attempt.attempt_id,
            candidate_id=self._attempt.candidate_id,
            session_calibration_sha256=self.session_sha256,
            measured_start=measured_start,
            decision_timestamp_s=decision_timestamp_s,
            output_dir=output)
        verify_guarded_axial_handoff(report)
        self._guarded_axial_index += 1
        return report

    def observe_stage(
        self, stage: str, status: bool | None, *, timestamp_s: float,
        evidence_refs: Mapping[str, str],
    ) -> AttemptRecord:
        if stage == "reorient_success":
            raise ValueError("use observe_repose_landing for the target-pose label")
        if self._attempt is not None and self._attempt.candidate_id is None:
            raise ValueError("repose and insertion attempt labels must stay separate")
        if stage == "grasp_success" and status is True:
            if (self._lift_checkpoint is None or
                    self._lift_checkpoint.grasp_success is not True or
                    self._attempt is None or
                    self._lift_checkpoint.attempt_id !=
                    self._attempt.attempt_id or
                    self._lift_checkpoint.candidate_id !=
                    self._attempt.candidate_id or
                    float(timestamp_s) !=
                    self._lift_checkpoint.lift_completed_at_s or
                    self._lift_report_path is None or
                    not isinstance(evidence_refs, Mapping) or
                    evidence_refs.get("vlm_observation") !=
                    str(self._lift_report_path) or
                    evidence_refs.get(
                        "raw_lift_visual" if
                        getattr(self._lift_checkpoint, "evidence_kind", None) ==
                        "raw_visual"
                        else "key_wrist_check") !=
                    str(self._lift_report_path) or
                    self._lift_execution_path is None or
                    evidence_refs.get("lift_execution") !=
                    str(self._lift_execution_path) or
                    not self._lift_execution_path.is_file() or
                    self._lift_execution_sha256 is None or
                    hashlib.sha256(
                        self._lift_execution_path.read_bytes()).hexdigest() !=
                    self._lift_execution_sha256 or
                    not self._lift_report_path.is_file() or
                    self._lift_report_sha256 is None or
                    hashlib.sha256(
                        self._lift_report_path.read_bytes()).hexdigest() !=
                    self._lift_report_sha256):
                raise ValueError("grasp success needs this attempt's bound lift checkpoint")
            if isinstance(self._lift_checkpoint, LiftCheckpoint):
                verify_lift_checkpoint(self._lift_report_path)
        if stage == "reset_success" and status is True:
            raise ValueError("use observe_reset_landing for verified reset success")
        if stage == "preinsert_reached" and status is True:
            if (self._attempt is None or
                    self._postlift_preflight is None or
                    self._postlift_preflight.status !=
                    "sampled_postlift_preflight_pass" or
                    self._postlift_report_path is None or
                    not isinstance(evidence_refs, Mapping) or
                    evidence_refs.get("postlift_preflight") !=
                    str(self._postlift_report_path) or
                    not self._postlift_report_path.is_file() or
                    self._postlift_report_sha256 is None or
                    hashlib.sha256(
                        self._postlift_report_path.read_bytes()).hexdigest() !=
                        self._postlift_report_sha256):
                raise ValueError("preinsert arrival needs this attempt's passing post-lift plan")
            if (self._preinsert_checkpoint is None or
                    self._preinsert_checkpoint.preinsert_reached is not True or
                    self._preinsert_checkpoint.attempt_id !=
                    self._attempt.attempt_id or
                    self._preinsert_checkpoint.candidate_id !=
                    self._attempt.candidate_id or
                    self._preinsert_report_path is None or
                    evidence_refs.get("preinsert_checkpoint") !=
                    str(self._preinsert_report_path) or
                    not self._preinsert_report_path.is_file() or
                    self._preinsert_report_sha256 is None or
                    hashlib.sha256(
                        self._preinsert_report_path.read_bytes()).hexdigest() !=
                        self._preinsert_report_sha256):
                raise ValueError("preinsert arrival needs this attempt's observed checkpoint")
            checkpoint_record = verify_preinsert_checkpoint(
                self._preinsert_report_path)
            if (checkpoint_record["preinsert_reached"] is not True or
                    float(timestamp_s) <
                    checkpoint_record["observation_completed_at_s"] or
                    evidence_refs.get("trajectory") !=
                    checkpoint_record["transfer_execution_path"] or
                    evidence_refs.get("grasp_state") !=
                    checkpoint_record["transfer_execution_path"] or
                    evidence_refs.get("key_socket_pose") !=
                    str(self._preinsert_report_path) or
                    evidence_refs.get("preinsert_image") !=
                    str(Path(checkpoint_record["raw_bundle"]) /
                        "manifest.json")):
                raise ValueError("preinsert stage contradicts verified checkpoint")
            if float(timestamp_s) < max(
                    self._postlift_preflight.key_capture_timestamp_s,
                    self._postlift_preflight.joint_timestamp_s):
                raise ValueError("preinsert observation predates post-lift replan")
        return self._record(lambda row: row.record_stage(
            stage, status, timestamp_s=timestamp_s,
            evidence_refs=evidence_refs))

    def observe_diagnostic_label(
        self, stage: str, status: bool | None, *, timestamp_s: float,
        evidence_refs: Mapping[str, str], detail: dict | None = None,
    ) -> AttemptRecord:
        """Persist a process-quality annotation without affecting policy."""
        if self._attempt is not None and self._attempt.candidate_id is None:
            raise ValueError("repose has no insertion-entry diagnostic")
        return self._record(lambda row: row.record_diagnostic_label(
            stage, status, timestamp_s=timestamp_s,
            evidence_refs=evidence_refs, detail=detail))

    def prepare_failed_insertion_return(
        self, *, planner, withdrawn_state: LiveRobotState,
        withdrawal_evidence_path: Path, limits: PathAuditLimits,
        release_height_m: float, minimum_rest_socket_clearance_m: float,
        minimum_board_edge_clearance_m: float,
        minimum_release_key_clearance_m: float,
        max_withdrawal_state_gap_s: float,
        max_arm_hand_skew_s: float,
        max_hand_command_error_raw: float,
        max_arm_velocity_rad_s: float,
    ):
        """Plan this attempt's held return from a logged axial withdrawal.

        Reuse the saved post-lift relation (nominal for cylinder), frozen socket world,
        original tabletop key pose, Franka v8 planning primitives and a fully
        open/clear-view release goal. This does not command motors or assert
        that the key landed successfully.
        """
        if (self.current_decision().action !=
                "recover_held_key_then_reobserve" or
                self._attempt is None or self._attempt_dir is None or
                self._preflight is None or self._postlift_preflight is None or
                self._postlift_preflight.status !=
                "sampled_postlift_preflight_pass" or
                self._postlift_report_path is None or
                self._postlift_report_sha256 is None or
                not self._postlift_report_path.is_file() or
                hashlib.sha256(self._postlift_report_path.read_bytes()).hexdigest()
                != self._postlift_report_sha256):
            raise ValueError("failed return needs this insertion attempt's held relation")
        if (not isinstance(withdrawn_state, LiveRobotState) or
                not isinstance(limits, PathAuditLimits) or
                not math.isfinite(float(max_withdrawal_state_gap_s)) or
                max_withdrawal_state_gap_s <= 0):
            raise ValueError("failed return needs fresh measured state and limits")
        withdrawn_state.validate(
            max_arm_hand_skew_s=max_arm_hand_skew_s,
            max_hand_command_error_raw=max_hand_command_error_raw,
            max_arm_velocity_rad_s=max_arm_velocity_rad_s)
        withdrawal_path = Path(withdrawal_evidence_path).expanduser().resolve()
        withdrawal = json.loads(withdrawal_path.read_text(encoding="utf-8"))
        insertion_at = next(
            row["timestamp_s"] for row in reversed(self._attempt.events)
            if row["stage"] == "insertion_success")
        completed = float(withdrawal.get("completed_at_s", float("nan")))
        stock_force_withdrawal = (
            withdrawal.get("source") == "stock_franka_force_stop_follow")
        # The stock ascent has already ended. Its caller reads a newer
        # measured state and replans the held return from those joints. Keep
        # the controller gap bound for a separately commissioned source.
        if (withdrawal.get("schema") !=
                "precision_insertion_guarded_withdrawal_v1" or
                withdrawal.get("attempt_id") != self._attempt.attempt_id or
                withdrawal.get("candidate_id") != self._attempt.candidate_id or
                withdrawal.get("status") != "withdrawn_to_preinsert_hold" or
                withdrawal.get("source") not in {
                    "commissioned_guarded_controller",
                    "stock_franka_force_stop_follow"} or
                withdrawal.get("key_still_held") is not True or
                withdrawal.get("safety_abort") is not stock_force_withdrawal or
                not math.isfinite(completed) or
                (completed <= self._attempt.started_at_s if stock_force_withdrawal
                 else completed <= insertion_at) or
                (stock_force_withdrawal and completed > insertion_at) or
                withdrawn_state.sample_timestamp_s <= completed or
                (not stock_force_withdrawal and
                 withdrawn_state.sample_timestamp_s - completed >
                 max_withdrawal_state_gap_s)):
            raise ValueError("failed return needs this attempt's recent held withdrawal")
        return self._plan_held_return_from_state(
            planner=planner, held_state=withdrawn_state,
            held_start_path=withdrawal_path, origin="insertion",
            limits=limits, release_height_m=release_height_m,
            minimum_rest_socket_clearance_m=minimum_rest_socket_clearance_m,
            minimum_board_edge_clearance_m=minimum_board_edge_clearance_m,
            minimum_release_key_clearance_m=minimum_release_key_clearance_m)

    def prepare_failed_transfer_return(
        self, *, planner, held_state: LiveRobotState,
        limits: PathAuditLimits, release_height_m: float,
        minimum_rest_socket_clearance_m: float,
        minimum_board_edge_clearance_m: float,
        minimum_release_key_clearance_m: float,
        max_transfer_state_gap_s: float,
        max_arm_hand_skew_s: float,
        max_hand_command_error_raw: float,
        max_arm_velocity_rad_s: float,
    ):
        """Plan a held key's return after a completed but misaligned transfer.

        An incomplete or aborted transfer has an unknown key state and cannot
        take this path. It remains a supervised-recovery case.
        """
        if (self.current_decision().action != "recover_key_then_reobserve" or
                self._attempt is None or self._attempt_dir is None or
                self._attempt.labels["preinsert_reached"] is not False or
                self._preinsert_checkpoint is None or
                not visible_held_transfer_return(
                    self._preinsert_checkpoint.reason,
                    self._preinsert_checkpoint.visual.status) or
                self._preinsert_report_path is None or
                self._preinsert_report_sha256 is None or
                not self._preinsert_report_path.is_file() or
                hashlib.sha256(self._preinsert_report_path.read_bytes()).hexdigest()
                != self._preinsert_report_sha256 or
                self._preflight is None or self._postlift_preflight is None or
                self._postlift_preflight.status !=
                "sampled_postlift_preflight_pass" or
                self._postlift_report_path is None or
                self._postlift_report_sha256 is None or
                not self._postlift_report_path.is_file() or
                hashlib.sha256(self._postlift_report_path.read_bytes()).hexdigest()
                != self._postlift_report_sha256):
            raise ValueError("transfer return needs this attempt's held relation")
        observed = verify_preinsert_checkpoint(self._preinsert_report_path)
        if (observed["attempt_id"] != self._attempt.attempt_id or
                observed["candidate_id"] != self._attempt.candidate_id or
                observed["preinsert_reached"] is not False or
                not visible_held_transfer_return(
                    observed["reason"], observed["visual"]["status"])):
            raise ValueError("transfer return needs its unchanged visible hold")
        if (not isinstance(held_state, LiveRobotState) or
                not isinstance(limits, PathAuditLimits) or
                not math.isfinite(float(max_transfer_state_gap_s)) or
                max_transfer_state_gap_s <= 0):
            raise ValueError("transfer return needs recent measured state")
        held_state.validate(
            max_arm_hand_skew_s=max_arm_hand_skew_s,
            max_hand_command_error_raw=max_hand_command_error_raw,
            max_arm_velocity_rad_s=max_arm_velocity_rad_s)
        transfer_path = self._attempt_dir / "transfer_execution.json"
        transfer = _transfer_log(transfer_path, self._attempt)
        if (transfer.get("session_calibration_sha256") !=
                self.session_sha256 or
                transfer.get("postlift_report_path") !=
                str(self._postlift_report_path) or
                transfer.get("postlift_report_sha256") !=
                self._postlift_report_sha256):
            raise ValueError("transfer return changed its held preflight")
        completed = float(transfer["completed_at_s"])
        if (transfer["measurement"] != {
                "trajectory_complete": True, "safety_abort": False,
                "grasp_held": True} or
                held_state.sample_timestamp_s <= completed or
                held_state.sample_timestamp_s - completed >
                max_transfer_state_gap_s):
            raise ValueError("transfer return requires a completed held transfer")
        return self._plan_held_return_from_state(
            planner=planner, held_state=held_state,
            held_start_path=transfer_path, origin="transfer", limits=limits,
            release_height_m=release_height_m,
            minimum_rest_socket_clearance_m=minimum_rest_socket_clearance_m,
            minimum_board_edge_clearance_m=minimum_board_edge_clearance_m,
            minimum_release_key_clearance_m=minimum_release_key_clearance_m)

    def _plan_held_return_from_state(
        self, *, planner, held_state: LiveRobotState,
        held_start_path: Path, origin: str, limits: PathAuditLimits,
        release_height_m: float, minimum_rest_socket_clearance_m: float,
        minimum_board_edge_clearance_m: float,
        minimum_release_key_clearance_m: float,
    ):
        """Reuse the same socket-aware held motion for both failure stages."""
        held_relation = self._postlift_preflight.relation
        observed_command = (
            self._postlift_preflight.T_key_hand_command
            if isinstance(self._postlift_preflight, PostLiftPreflight)
            else None)
        relation = validate_se3(
            (observed_command if observed_command is not None else
             held_relation.T_key_hand_command
             if isinstance(self._postlift_preflight, (
                 BoundedPostLiftPreflight, NominalPostLiftPreflight))
             and held_relation.T_key_hand_command is not None else
             held_relation.T_key_hand),
            name="failed-return post-lift T_key_hand")
        rest = admitted_key_pose_robot(self._preflight)
        held = plan_repose_held_from_state(
            planner=planner, trial_scene=self._preflight.trial_scene,
            shared_root=self.shared_root, calibration=self.calibration,
            mode=self.mode, T_key_hand=relation,
            measured_start_q=held_state.full_q,
            T_robot_key_rest=rest, release_height_m=release_height_m,
            minimum_rest_socket_clearance_m=(
                minimum_rest_socket_clearance_m),
            minimum_board_edge_clearance_m=(
                minimum_board_edge_clearance_m), limits=limits)
        if held.status != "sampled_held_path_pass_release_unplanned":
            raise ValueError(f"failed held return was rejected: {held.status}")
        from autodex.utils.robot_config import FR3_CLEAR_VIEW
        spec = full_dof_end_effector_spec(len(held_state.full_q))

        release = plan_repose_release_exit(
            planner=planner, trial_scene=self._preflight.trial_scene,
            shared_root=self.shared_root, calibration=self.calibration,
            mode=self.mode, held_plan=held, release_hand_q=spec.open_q,
            retreat_goal_arm_q=FR3_CLEAR_VIEW,
            minimum_release_key_clearance_m=(
                minimum_release_key_clearance_m), limits=limits)
        if release.status != "nominal_release_exit_path_pass_drop_unobserved":
            raise ValueError(f"failed return release was rejected: {release.status}")
        report = write_failed_return_plan(
            output_dir=self._attempt_dir / (
                "failed_transfer_return_preflight" if origin == "transfer"
                else "failed_return_preflight"),
            attempt_id=self._attempt.attempt_id,
            candidate_id=self._attempt.candidate_id,
            session_calibration_sha256=self.session_sha256,
            catalog_sha256=self.catalog_sha256,
            **({"transfer_evidence_path": held_start_path} if origin ==
               "transfer" else {"withdrawal_evidence_path": held_start_path}),
            postlift_report_path=self._postlift_report_path,
            withdrawn_state=held_state,
            held=held, release=release)
        return held, release, report

    def reset_landing_geometry(
        self, *, key_observation: KeyPoseObservation,
        max_pose_error_deg: float,
    ) -> dict:
        """Compare a fresh tabletop key with this attempt's original pose/XY."""
        if self._preflight is None or not isinstance(key_observation, KeyPoseObservation):
            raise ValueError("original-pose comparison needs a live trial and key")
        c2r = validate_se3(self.calibration.record.get("c2r"),
                           name="session C2R")
        original = admitted_key_pose_robot(self._preflight)
        observed = validate_se3(
            np.linalg.inv(c2r) @ key_observation.pose_world,
            name="reset-landed T_robot_key")
        mesh = _load_mesh(AssetPaths(self.shared_root, self.mode).raw_mesh(
            self.mode.key_object))
        landed, raw_support_distance = snap_mesh_pose_to_support_plane(
            mesh_vertices_local=getattr(mesh, "vertices", mesh.bounds),
            T_robot_object=observed, calibration=self.calibration)
        landed = validate_se3(
            landed, name="support-normalized reset-landed T_robot_key")
        classification = classify_key_tabletop_pose(
            mode=self.mode, shared_root=self.shared_root,
            pose_robot_key=landed,
            max_rotation_error_deg=max_pose_error_deg)
        center_local = np.asarray(mesh.bounds, dtype=np.float64).mean(axis=0)
        if center_local.shape != (3,) or not np.all(np.isfinite(center_local)):
            raise ValueError("key CAD has no finite physical center")
        original_xy = (original[:3, :3] @ center_local + original[:3, 3])[:2]
        landed_xy = (landed[:3, :3] @ center_local + landed[:3, 3])[:2]
        return {
            "original_T_robot_key": original,
            "observed_T_robot_key": observed,
            "landed_T_robot_key": landed,
            "raw_minimum_support_plane_distance_m": raw_support_distance,
            "support_normalization_translation_robot_m": tuple(float(v) for v in (
                landed[:3, 3] - observed[:3, 3])),
            "classification": classification,
            "target_pose_stem": self._preflight.pose_class["stem"],
            "original_center_xy_robot_m": tuple(float(v) for v in original_xy),
            "key_center_local_m": tuple(float(v) for v in center_local),
            "center_xy_displacement_m": float(np.linalg.norm(
                landed_xy - original_xy)),
        }

    def observe_reset_landing(
        self, *, key_observation: KeyPoseObservation,
        key_evidence_dir: Path, recovery_log_path: Path,
        timestamp_s: float, max_pose_error_deg: float,
        max_return_center_shift_m: float, support_tolerance_m: float,
        minimum_rest_socket_clearance_m: float,
        minimum_board_edge_clearance_m: float,
        restoration_evidence_paths: tuple[Path, ...] = (),
    ) -> AttemptRecord:
        """Verify a manual or bound automatic return from a fresh key pose.

        This does not extract the key or execute reset motion. A verified
        insertion ends this session; reset may only follow a non-successful
        attempt.
        """
        if (self._attempt is not None and
                self._attempt.labels["insertion_success"] is True):
            raise ValueError("successful insertion ended this session")
        if (self._attempt is None or self._attempt.candidate_id is None or
                self._attempt_dir is None or self._preflight is None or
                not self._attempt.events or
                any(event["stage"] == "reset_success"
                    for event in self._attempt.events) or
                not isinstance(key_observation, KeyPoseObservation) or
                key_observation.phase != "tabletop"):
            raise ValueError("no insertion attempt awaits a tabletop reset check")
        maximum_shift = float(max_return_center_shift_m)
        if not math.isfinite(maximum_shift) or maximum_shift <= 0:
            raise ValueError("return center-shift limit must be positive")
        recovery_file = Path(recovery_log_path).expanduser().resolve()
        recovery_bytes = recovery_file.read_bytes()
        recovery = json.loads(recovery_bytes)
        if not isinstance(recovery, dict):
            raise ValueError("recovery log must be a JSON object")
        if recovery.get("schema") == "precision_insertion_failed_return_execution_v1":
            if (self.current_decision().action not in {
                    "recover_held_key_then_reobserve",
                    "recover_key_then_reobserve"} or
                    self._postlift_report_path is None or
                    self._postlift_report_sha256 is None or
                    not self._postlift_report_path.is_file() or
                    hashlib.sha256(self._postlift_report_path.read_bytes()).hexdigest()
                    != self._postlift_report_sha256):
                raise ValueError("automatic return needs this held-key attempt")
            execution = verify_failed_return_execution(
                path=recovery_file, attempt_id=self._attempt.attempt_id,
                candidate_id=self._attempt.candidate_id,
                attempt_started_at_s=self._attempt.started_at_s,
                session_calibration_sha256=self.session_sha256,
                catalog_sha256=self.catalog_sha256)
            plan = json.loads(Path(execution["plan_report"]["path"]).read_text(
                encoding="utf-8"))
            expected_origin = (
                "transfer" if self.current_decision().action ==
                "recover_key_then_reobserve" else "insertion")
            if plan.get("return_origin", "insertion") != expected_origin:
                raise ValueError("automatic return is from another failure stage")
            if plan["sources"]["postlift_report"] != {
                    "path": str(self._postlift_report_path.resolve()),
                    "sha256": self._postlift_report_sha256}:
                raise ValueError("automatic return differs from this held relation")
            completed = execution["exit_completed_at_s"]
            recovery_mode = (
                "planned_held_transfer_return" if expected_origin == "transfer"
                else "planned_held_return")
        elif recovery.get("schema") == (
                "precision_insertion_corrected_hold_recovery_v1"):
            completed = float(recovery.get("completed_at_s", float("nan")))
            plan_ref = recovery.get("plan")
            if (self.current_decision().action !=
                    "recover_corrected_hold_then_reobserve" or
                    self._attempt.failure_code != "preinsert_path_unavailable" or
                    recovery.get("attempt_id") != self._attempt.attempt_id or
                    recovery.get("candidate_id") != self._attempt.candidate_id or
                    recovery.get("hand_open") is not True or
                    recovery.get("clear_view_reached") is not True or
                    not math.isfinite(completed) or
                    not isinstance(plan_ref, dict) or
                    set(plan_ref) != {"path", "sha256"} or
                    not Path(plan_ref["path"]).is_file() or
                    hashlib.sha256(Path(plan_ref["path"]).read_bytes())
                    .hexdigest() != plan_ref["sha256"] or
                    recovery.get("measured_state", {}).get("schema") !=
                    "precision_insertion_live_robot_state_v1"):
                raise ValueError("corrected return lacks its measured execution")
            recovery_mode = "corrected_held_reverse_then_restore"
        elif recovery.get("schema") == (
                "precision_insertion_released_failure_clear_view_v1"):
            try:
                completed = float(recovery.get("completed_at_s", float("nan")))
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid released-key recovery time") from exc
            release_ref = recovery.get("poststroke_release")
            insertion = next((event for event in reversed(self._attempt.events)
                              if event["stage"] == "insertion_success"), None)
            if (self.current_decision().action !=
                    "recover_released_key_then_reobserve" or
                    insertion is None or insertion["value"] is not False or
                    recovery.get("attempt_id") != self._attempt.attempt_id or
                    recovery.get("candidate_id") != self._attempt.candidate_id or
                    recovery.get("clear_view_reached") is not True or
                    recovery.get("hand_open") is not True or
                    not isinstance(recovery.get("measured_state"), dict) or
                    recovery["measured_state"].get("schema") !=
                    "precision_insertion_live_robot_state_v1" or
                    not isinstance(recovery["measured_state"].get(
                        "sample_timestamp_s"), (int, float)) or
                    not math.isfinite(recovery["measured_state"][
                        "sample_timestamp_s"]) or
                    recovery["measured_state"]["sample_timestamp_s"] >
                    completed or not math.isfinite(completed) or
                    not isinstance(release_ref, dict) or
                    set(release_ref) != {"path", "sha256"} or
                    insertion["evidence_refs"].get("release_execution") !=
                    release_ref["path"] or
                    not Path(release_ref["path"]).is_file() or
                    hashlib.sha256(Path(release_ref["path"]).read_bytes())
                    .hexdigest() != release_ref["sha256"]):
                raise ValueError("released-key recovery lacks measured clear view")
            recovery_mode = "released_key_clear_view_then_restore"
        elif recovery.get("schema") == "precision_insertion_missed_grasp_clear_view_v1":
            try:
                completed = float(recovery.get("completed_at_s", float("nan")))
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid missed-grasp recovery completion time") from exc
            if (self.current_decision().action != "recover_key_then_reobserve" or
                    self._attempt.labels["grasp_success"] is not False or
                    recovery.get("attempt_id") != self._attempt.attempt_id or
                    recovery.get("candidate_id") != self._attempt.candidate_id or
                    recovery.get("clear_view_reached") is not True or
                    recovery.get("hand_open") is not True or
                    not isinstance(recovery.get("measured_state"), dict) or
                    recovery["measured_state"].get("schema") !=
                    "precision_insertion_live_robot_state_v1" or
                    recovery["measured_state"].get("sample_timestamp_s") !=
                    completed or
                    not math.isfinite(completed)):
                raise ValueError("missed-grasp recovery lacks measured clear view")
            recovery_mode = "autodex_missed_grasp_clear_view"
        elif recovery.get("schema") == "precision_insertion_automatic_open_clear_v1":
            try:
                completed = float(recovery.get("completed_at_s", float("nan")))
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid automatic recovery completion time") from exc
            measured = recovery.get("measured_state")
            if (self.current_decision().action != "recover_key_then_reobserve" or
                    recovery.get("attempt_id") != self._attempt.attempt_id or
                    recovery.get("candidate_id") != self._attempt.candidate_id or
                    recovery.get("method") !=
                    "open_at_stopped_pose_then_clear_view" or
                    recovery.get("clear_view_reached") is not True or
                    recovery.get("hand_open") is not True or
                    not isinstance(measured, dict) or
                    measured.get("schema") !=
                    "precision_insertion_live_robot_state_v1" or
                    measured.get("sample_timestamp_s") != completed or
                    not math.isfinite(completed)):
                raise ValueError("automatic recovery lacks measured clear view")
            recovery_mode = "automatic_open_clear_then_reobserve"
        else:
            try:
                completed = float(recovery.get("completed_at_s", float("nan")))
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid supervised recovery completion time") from exc
            if (recovery.get("schema") !=
                    "precision_insertion_supervised_reset_v1" or
                    recovery.get("attempt_id") != self._attempt.attempt_id or
                    recovery.get("method") != "supervised_manual_return" or
                    not isinstance(recovery.get("reviewed_by"), str) or
                    not recovery["reviewed_by"].strip() or
                    recovery.get("socket_clear") is not True or
                    recovery.get("hand_open") is not True or
                    not math.isfinite(completed)):
                raise ValueError("reset needs a later supervised recovery log")
            recovery_mode = "supervised_manual_return"
        if completed <= self._attempt.events[-1]["timestamp_s"]:
            raise ValueError("reset recovery did not follow the attempt")
        observation_time = float(timestamp_s)
        if (not math.isfinite(observation_time) or
                key_observation.capture_id == self._capture_id or
                key_observation.acquisition_interval_s[0] <= completed or
                key_observation.acquisition_interval_s[0] <=
                self._attempt.events[-1]["timestamp_s"] or
                observation_time < key_observation.acquisition_interval_s[1]):
            raise ValueError("reset landing needs fresh frames after recovery")
        evidence_dir = Path(key_evidence_dir).expanduser().resolve()
        manifest = verify_key_capture_artifacts(evidence_dir)
        saved = json.loads((evidence_dir / "key_observation.json")
                           .read_text(encoding="utf-8"))
        if (saved != key_observation.to_record() or
                manifest["capture_id"] != key_observation.capture_id or
                manifest["request_id"] != key_observation.request_id):
            raise ValueError("reset landing differs from saved key frames")
        if (_digest(self.calibration.record) != self.session_sha256 or
                _digest(self.catalog) != self.catalog_sha256):
            raise ValueError("frozen session or endpoint catalogue changed")
        geometry = self.reset_landing_geometry(
            key_observation=key_observation,
            max_pose_error_deg=max_pose_error_deg)
        landed = geometry["landed_T_robot_key"]
        classification = geometry["classification"]
        # A visual miss ends with a fresh key observation, not a commanded
        # placement target. The planned-rest footprint/socket checks do not
        # apply to an object already lying on the table.
        support = ({"planned_rest_target_gate_applied": False}
                   if recovery_mode == "autodex_missed_grasp_clear_view" else
                   validate_repose_rest_target(
                       shared_root=self.shared_root, mode=self.mode,
                       calibration=self.calibration, T_robot_key_rest=landed,
                       support_tolerance_m=support_tolerance_m,
                       minimum_rest_socket_clearance_m=(
                           minimum_rest_socket_clearance_m),
                       minimum_board_edge_clearance_m=(
                           minimum_board_edge_clearance_m)))
        shift = geometry["center_xy_displacement_m"]
        # A visually confirmed miss has no held key to place.  The fresh
        # supported tabletop observation is the next trial's start pose; the
        # previous grasp is excluded independently in preflight_next_key.
        success = (recovery_mode == "autodex_missed_grasp_clear_view" or
                   (classification["stem"] ==
                    self._preflight.pose_class["stem"] and
                    shift <= maximum_shift))
        report_path = self._attempt_dir / "reset_landing.json"
        self._write_exclusive(report_path, {
            "schema": "precision_insertion_reset_landing_v1",
            "attempt_id": self._attempt.attempt_id,
            "key_capture_id": key_observation.capture_id,
            "key_evidence_dir": str(evidence_dir),
            "key_evidence_manifest_sha256": hashlib.sha256(
                (evidence_dir / "evidence_manifest.json").read_bytes()).hexdigest(),
            "recovery_log": str(recovery_file),
            "recovery_log_sha256": hashlib.sha256(
                recovery_bytes).hexdigest(),
            "recovery_mode": recovery_mode,
            "restoration_evidence": [
                {"path": str(Path(path).expanduser().resolve()),
                 "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
                for path in restoration_evidence_paths],
            "target_pose_stem": self._preflight.pose_class["stem"],
            "observed_pose_class": classification,
            "observed_support": support,
            "center_xy_displacement_m": shift,
            "maximum_center_xy_displacement_m": maximum_shift,
            "reset_basis": ("fresh_observed_tabletop_key_pose" if
                            recovery_mode == "autodex_missed_grasp_clear_view"
                            else "original_pose_and_position"),
            "reset_success": success,
            "session_calibration_sha256": self.session_sha256,
            "catalog_sha256": self.catalog_sha256,
            "scope": "observed_tabletop_return_after_bound_recovery_not_inferred_drop_pose",
            "robot_ready": False,
        })
        return self._record(lambda row: row.record_stage(
            "reset_success", success, timestamp_s=timestamp_s,
            evidence_refs={
                "key_pose": str(evidence_dir / "key_observation.json"),
                "reset_assessment": str(report_path),
                "recovery_log": str(recovery_file),
            }))

    def observe_repose_landing(
        self, *, key_observation: KeyPoseObservation,
        key_evidence_dir: Path, timestamp_s: float,
        release_completed_at_s: float, release_evidence_path: Path,
        max_pose_error_deg: float, support_tolerance_m: float,
        minimum_rest_socket_clearance_m: float,
        minimum_board_edge_clearance_m: float,
    ) -> AttemptRecord:
        """Label repose only from a new supported, in-board key observation.

        A missing or ambiguous observation raises and keeps the label unknown.
        The release/exit log must be bound to this exact saved preflight and
        independently hashed controller records. Those records remain external
        assertions, not proof of physical repeatability.
        """
        if (self._attempt is None or self._attempt.candidate_id is not None or
                self._repose_preflight is None or
                self.current_decision().action != "await_repose_observation"):
            raise ValueError("no pending directed repose landing to observe")
        if not isinstance(key_observation, KeyPoseObservation):
            raise TypeError("landing needs an admitted fresh multi-view key pose")
        if key_observation.phase != "tabletop":
            raise ValueError("repose landing needs a tabletop key observation")
        release_time = float(release_completed_at_s)
        release_file = Path(release_evidence_path).expanduser().resolve()
        if self._repose_report_path is None or self._attempt_dir is None:
            raise ValueError("repose landing lacks its saved selected preflight")
        binding = json.loads((self._attempt_dir /
                              "repose_preflight_binding.json").read_text(
                                  encoding="utf-8"))
        report_hash = self._verify_repose_preflight_binding()
        if (binding.get("repose_report") != str(self._repose_report_path) or
                binding.get("repose_report_sha256") != report_hash or
                binding.get("session_calibration_sha256") !=
                self.session_sha256 or
                self._repose_preflight.selected_seed is None):
            raise ValueError("repose attempt/preflight binding changed")
        execution = verify_repose_execution_evidence(
            path=release_file, attempt_id=self._attempt.attempt_id,
            attempt_started_at_s=self._attempt.started_at_s,
            preflight_report_path=self._repose_report_path,
            preflight_report_sha256=report_hash,
            session_calibration_sha256=self.session_sha256,
            selected_seed=self._repose_preflight.selected_seed)
        if (not math.isfinite(release_time) or
                release_time < self._attempt.started_at_s or
                abs(release_time -
                    execution["release_completed_at_s"]) > 1e-6 or
                key_observation.acquisition_interval_s[0] <=
                execution["exit_completed_at_s"]):
            raise ValueError(
                "landing frames need a prior completed release and exit")
        evidence_dir = Path(key_evidence_dir).expanduser().resolve()
        manifest = verify_key_capture_artifacts(evidence_dir)
        saved_observation = json.loads((evidence_dir / "key_observation.json")
                                       .read_text(encoding="utf-8"))
        if (saved_observation != key_observation.to_record() or
                manifest["capture_id"] != key_observation.capture_id or
                key_observation.capture_id == self._capture_id or
                key_observation.acquisition_interval_s[0] <=
                self._attempt.started_at_s or
                float(timestamp_s) < key_observation.acquisition_interval_s[1]):
            raise ValueError("landing evidence predates repose or differs from saved frames")
        c2r = validate_se3(self.calibration.record.get("c2r"),
                           name="session C2R")
        T_robot_key = validate_se3(
            np.linalg.inv(c2r) @ key_observation.pose_world,
            name="observed landed T_robot_key")
        classification = classify_key_tabletop_pose(
            mode=self.mode, shared_root=self.shared_root,
            pose_robot_key=T_robot_key,
            max_rotation_error_deg=max_pose_error_deg)
        support = validate_repose_rest_target(
            shared_root=self.shared_root, mode=self.mode,
            calibration=self.calibration, T_robot_key_rest=T_robot_key,
            support_tolerance_m=support_tolerance_m,
            minimum_rest_socket_clearance_m=(
                minimum_rest_socket_clearance_m),
            minimum_board_edge_clearance_m=minimum_board_edge_clearance_m)
        success = classification["stem"] == self._repose_preflight.to_pose_stem
        assert self._attempt_dir is not None
        report_path = self._attempt_dir / "repose_landing.json"
        self._write_exclusive(report_path, {
            "schema": "precision_insertion_repose_landing_v1",
            "capture_id": key_observation.capture_id,
            "key_evidence_dir": str(evidence_dir),
            "key_evidence_manifest_sha256": hashlib.sha256(
                (evidence_dir / "evidence_manifest.json").read_bytes()).hexdigest(),
            "release_completed_at_s": release_time,
            "release_evidence_path": str(release_file),
            "release_evidence_sha256": execution["sha256"],
            "release_exit_completed_at_s": execution["exit_completed_at_s"],
            "release_source_records": execution["source_records"],
            "target_pose_stem": self._repose_preflight.to_pose_stem,
            "observed_pose_class": classification,
            "observed_support": support,
            "reorient_success": success,
            "robot_ready": False,
        })
        return self._record(lambda row: row.record_stage(
            "reorient_success", success, timestamp_s=timestamp_s,
            evidence_refs={
                "key_pose": str(evidence_dir / "key_observation.json"),
                "tabletop_classification": str(report_path),
                "release_execution": str(release_file),
            }))

    def observe_insertion(
        self, evidence, *, timestamp_s: float,
        evidence_refs: Mapping[str, str], checkpoint_path: Path,
    ) -> AttemptRecord:
        """Record only an insertion result backed by this attempt's saved VLM."""
        path = Path(checkpoint_path).expanduser().resolve()
        report = verify_insertion_checkpoint(path)
        sources = json.loads(Path(report["metric_record_path"]).read_text(
            encoding="utf-8"))["source_records"]
        expected_refs = {
            "vlm_observation": str(path),
            "vlm_observation_sha256": hashlib.sha256(
                path.read_bytes()).hexdigest(),
            "guarded_execution": report["metric_record_path"],
            **{name: sources[name]["path"] for name in (
                "alignment", "force_trace", "grasp_state")},
        }
        expected_refs["key_depth"] = (
            report["key_depth_admissibility"]["depth_report_path"]
            if report["key_depth_admissibility"]["status"] ==
                "admitted_exposed_length_cad" else
            sources["key_depth"]["path"])
        handoff_ref = report.get("guarded_axial_handoff")
        if handoff_ref is not None:
            expected_refs["guarded_axial_handoff"] = handoff_ref["path"]
        if (self._attempt is None or
                report["attempt_id"] != self._attempt.attempt_id or
                report["candidate_id"] != self._attempt.candidate_id or
                report["session_calibration_sha256"] != self.session_sha256 or
                report["target_depth_m"] != self.mode.target_depth_m or
                report["decision_timestamp_s"] != float(timestamp_s) or
                not isinstance(evidence, InsertionEvidence) or
                json.loads(json.dumps(evidence.__dict__)) !=
                report["evidence"] or
                not isinstance(evidence_refs, Mapping) or
                any(evidence_refs.get(name) != value
                    for name, value in expected_refs.items())):
            raise ValueError("insertion label needs this attempt's bound checkpoint")
        preinsert_events = [event for event in self._attempt.events
                            if event["stage"] == "preinsert_reached" and
                            event["value"] is True]
        retry_events = [event for event in self._attempt.events
                        if event["stage"] == "xy_retry"]
        if len(preinsert_events) != 1:
            raise ValueError("insertion checkpoint has no observed pre-insertion hold")
        if not retry_events:
            before_root = Path(report["preinsert_bundle"])
            reference = (
                "key_socket_pose", before_root / "key_observation.json"
            ) if report["preinsert_capture_kind"] == "held_key_pose" else (
                "preinsert_image", before_root / "manifest.json")
            if preinsert_events[0]["evidence_refs"].get(
                    reference[0]) != str(reference[1]):
                raise ValueError("insertion checkpoint used another pre-insertion image")
            if handoff_ref is not None:
                handoff = verify_guarded_axial_handoff(
                    Path(handoff_ref["path"]))
                if (preinsert_events[0]["evidence_refs"].get(
                        "preinsert_checkpoint") !=
                        handoff["preinsert_report_path"]):
                    raise ValueError(
                        "guarded handoff differs from the observed arrival event")
        else:
            if (len(retry_events) != 1 or handoff_ref is None or
                    self.current_decision().action !=
                    "await_retry_execution_and_observation"):
                raise ValueError("XY retry needs its own observed checkpoint")
            handoff = verify_observed_retry_axial_handoff(
                Path(handoff_ref["path"]))
            arrival = verify_observed_retry_arrival(
                Path(handoff["arrival_report_path"]))
            if (arrival["raw_bundle"] != report["preinsert_bundle"] or
                    arrival["retry_arrived"] is not True or
                    handoff["xy_preflight_report_path"] !=
                    retry_events[-1]["evidence_refs"].get("live_preflight") or
                    report["preinsert_reached_at_s"] !=
                    arrival["observation_completed_at_s"] or
                    evidence_refs.get("observed_retry_arrival") !=
                    handoff["arrival_report_path"]):
                raise ValueError("XY retry VLM used another corrected hold")
        mode = report.get("label_mode", "evidence_fused")
        if mode == "evidence_fused":
            return self._record(lambda row: row.record_insertion_evidence(
                evidence, timestamp_s=timestamp_s, evidence_refs=evidence_refs))
        return self._record(lambda row: row.record_insertion_decision(
            evidence, label_mode=mode,
            manual_annotation=report.get("manual_annotation"),
            timestamp_s=timestamp_s, evidence_refs=evidence_refs))

    def observe_stock_force_stop(
        self, *, metric_record_path: Path, withdrawal_record_path: Path,
        timestamp_s: float,
    ) -> AttemptRecord:
        """Record a contact failure only after a bound reverse-axis ascent."""
        if (self.current_decision().action !=
                "await_guarded_insertion_and_observation" or
                self._attempt is None or self._attempt_dir is None):
            raise ValueError("force stop needs this held insertion attempt")
        metric_path = Path(metric_record_path).expanduser().resolve()
        withdrawal_path = Path(withdrawal_record_path).expanduser().resolve()
        if (not metric_path.is_relative_to(self._attempt_dir.resolve()) or
                not withdrawal_path.is_relative_to(self._attempt_dir.resolve())):
            raise ValueError("force stop records belong to another attempt")
        metric, _, completed = _metric_record(
            metric_path, attempt_id=self._attempt.attempt_id,
            candidate_id=self._attempt.candidate_id,
            session_calibration_sha256=self.session_sha256)
        withdrawal = json.loads(withdrawal_path.read_text(encoding="utf-8"))
        if (metric["schema"] !=
                "precision_insertion_stock_force_execution_v1" or
                metric["measurement"]["safety_abort"] is not True or
                metric["stock_result"].get("retreat_completed") is not True or
                withdrawal.get("schema") !=
                "precision_insertion_guarded_withdrawal_v1" or
                withdrawal.get("source") != "stock_franka_force_stop_follow" or
                withdrawal.get("status") != "withdrawn_to_preinsert_hold" or
                withdrawal.get("attempt_id") != self._attempt.attempt_id or
                withdrawal.get("candidate_id") != self._attempt.candidate_id or
                withdrawal.get("completed_at_s") != completed or
                withdrawal.get("key_still_held") is not True or
                withdrawal.get("safety_abort") is not True or
                withdrawal.get("metric_record") != {
                    "path": str(metric_path), "sha256": hashlib.sha256(
                        metric_path.read_bytes()).hexdigest()} or
                float(timestamp_s) <= completed):
            raise ValueError("force stop has no verified held-key ascent")
        evidence = InsertionEvidence(
            "unobservable", None, None, None, True, True)
        refs = {"force_trace": str(metric_path),
                "axial_withdrawal": str(withdrawal_path),
                "guarded_execution": str(metric_path)}
        return self._record(lambda row: row.record_insertion_evidence(
            evidence, timestamp_s=timestamp_s, evidence_refs=refs))

    def prepare_observed_insertion_label(
        self, *, preinsert_bundle: Path, final_bundle: Path,
        metric_record_path: Path, backend: ImageVLM,
        decision_timestamp_s: float, max_phase_skew_s: float,
        max_preinsert_age_s: float, max_final_observation_gap_s: float,
        minimum_visual_views: int = 2,
        depth_report_path: Path | None = None,
        depth_commissioning_path: Path | None = None,
        retry_arrival_report_path: Path | None = None,
        label_mode: str = "evidence_fused",
        manual_annotation: dict | None = None,
    ) -> dict:
        """Persist paired VLM frames and external metric sources, then label.

        This is a read-only observation path. Guarded motion, calibrated key
        depth and force samples must come from separately commissioned producers.
        Unknown visual/metric evidence is recorded as unknown, not success.
        """
        if (self._attempt is None or self._attempt_dir is None or
                self._attempt.candidate_id is None or
                self.current_decision().action not in {
                    "await_guarded_insertion_and_observation",
                    "await_retry_execution_and_observation"}):
            raise ValueError("no held-key insertion attempt awaits observation")
        preinsert_events = [event for event in self._attempt.events
                            if event["stage"] == "preinsert_reached" and
                            event["value"] is True]
        if len(preinsert_events) != 1:
            raise ValueError("insertion needs one observed pre-insertion hold")
        before_root = Path(preinsert_bundle).expanduser().resolve()
        is_key_capture = (before_root / "evidence_manifest.json").is_file()
        before_file = (before_root / "key_observation.json" if is_key_capture
                       else before_root / "manifest.json")
        before_record = json.loads(before_file.read_text(encoding="utf-8"))
        if is_key_capture and (
                before_record.get("key_object") != self.mode.key_object or
                before_record.get("family") != self.mode.family):
            raise ValueError("pre-insertion capture is for another key")
        retry_events = [event for event in self._attempt.events
                        if event["stage"] == "xy_retry"]
        if retry_events:
            if (len(retry_events) != 1 or
                    self.current_decision().action !=
                    "await_retry_execution_and_observation" or
                    retry_arrival_report_path is None):
                raise ValueError("XY retry needs its corrected arrival")
            arrival_path = Path(retry_arrival_report_path).expanduser().resolve()
            arrival = verify_observed_retry_arrival(arrival_path)
            if (arrival["retry_arrived"] is not True or
                    arrival["attempt_id"] != self._attempt.attempt_id or
                    arrival["candidate_id"] != self._attempt.candidate_id or
                    arrival["raw_bundle"] != str(before_root) or
                    arrival["xy_preflight_report_path"] !=
                    retry_events[-1]["evidence_refs"].get("live_preflight")):
                raise ValueError("XY retry images differ from corrected arrival")
            reached_at = arrival["observation_completed_at_s"]
        elif retry_arrival_report_path is not None:
            raise ValueError("first insertion cannot use a retry arrival")
        else:
            reached_at = preinsert_events[0]["timestamp_s"]
        metric = json.loads(Path(metric_record_path).read_text(encoding="utf-8"))
        if not retry_events and (preinsert_events[0]["evidence_refs"].get(
                "key_socket_pose" if is_key_capture else "preinsert_image") !=
              str(before_file)):
            raise ValueError("pre-insertion VLM image differs from arrival observation")
        report = assess_insertion_checkpoint(
            attempt_id=self._attempt.attempt_id,
            candidate_id=self._attempt.candidate_id,
            target_depth_m=self.mode.target_depth_m,
            session_calibration_sha256=self.session_sha256,
            preinsert_bundle=before_root, final_bundle=final_bundle,
            metric_record_path=metric_record_path,
            preinsert_reached_at_s=reached_at,
            decision_timestamp_s=decision_timestamp_s, backend=backend,
            max_phase_skew_s=max_phase_skew_s,
            max_preinsert_age_s=max_preinsert_age_s,
            max_final_observation_gap_s=max_final_observation_gap_s,
            minimum_visual_views=minimum_visual_views,
            depth_report_path=depth_report_path,
            depth_commissioning_path=depth_commissioning_path,
            label_mode=label_mode,
            manual_annotation=manual_annotation)
        output = (self._attempt_dir / "insertion_assessments" /
                  f"{self._insertion_assessment_index:03d}")
        path = write_insertion_checkpoint(report, output)
        verify_insertion_checkpoint(path)
        sources = metric.get("source_records")
        if sources is None and metric.get("schema") == (
                "precision_insertion_stock_force_execution_v1"):
            metric_source = str(Path(metric_record_path).expanduser().resolve())
            sources = {name: {"path": metric_source} for name in (
                "key_depth", "alignment", "force_trace", "grasp_state")}
        if sources is None:
            raise ValueError("insertion metric lacks evidence sources")
        refs = {
            "vlm_observation": str(path),
            "vlm_observation_sha256": hashlib.sha256(
                path.read_bytes()).hexdigest(),
            "key_depth": (
                report["key_depth_admissibility"]["depth_report_path"]
                if report["key_depth_admissibility"]["status"] ==
                    "admitted_exposed_length_cad" else
                sources["key_depth"]["path"]),
            "alignment": sources["alignment"]["path"],
            "force_trace": sources["force_trace"]["path"],
            "grasp_state": sources["grasp_state"]["path"],
            "guarded_execution": str(Path(metric_record_path).resolve()),
        }
        if report["guarded_axial_handoff"] is not None:
            refs["guarded_axial_handoff"] = report[
                "guarded_axial_handoff"]["path"]
        if retry_events:
            if report["guarded_axial_handoff"] is None:
                raise ValueError("XY retry needs a bound guarded axial stroke")
            handoff = verify_observed_retry_axial_handoff(
                Path(report["guarded_axial_handoff"]["path"]))
            if handoff["arrival_report_path"] != str(arrival_path):
                raise ValueError("XY retry guarded stroke used another arrival")
            refs["observed_retry_arrival"] = str(arrival_path)
        self.observe_insertion(
            InsertionEvidence(**report["evidence"]),
            timestamp_s=decision_timestamp_s, evidence_refs=refs,
            checkpoint_path=path)
        self._insertion_assessment_index += 1
        return report

    @property
    def initial_key_evidence_dir(self) -> Path | None:
        """Initial tabletop pixels bound to the currently selected attempt."""
        return self._key_evidence_dir

    def prepare_released_insertion_label(
        self, *, initial_key_bundle: Path, preinsert_bundle: Path,
        final_bundle: Path, metric_record_path: Path,
        release_record_path: Path, backend: ImageVLM,
        final_capture=None,
        decision_timestamp_s: float, max_phase_skew_s: float,
        minimum_visual_views: int = 2, label_mode: str = "vlm_only",
        manual_annotation: dict | None = None,
        target_depth_m: float | None = None,
    ) -> dict:
        """Label the released key from final socket views.

        Initial/final captures stay paired as checkpoint evidence. The saved
        held pre-insertion bundle remains available for failed-trial XY and is
        never shown to this success classifier.
        """
        if (self._attempt is None or self._attempt_dir is None or
                self._attempt.candidate_id is None or
                self.current_decision().action !=
                "await_guarded_insertion_and_observation"):
            raise ValueError("no insertion attempt awaits released-key observation")
        if self._key_evidence_dir is None:
            raise ValueError("released-key comparison lacks initial perception")
        initial_root = Path(initial_key_bundle).expanduser().resolve()
        preinsert_root = Path(preinsert_bundle).expanduser().resolve()
        if initial_root != self._key_evidence_dir:
            raise ValueError("released-key comparison used another initial key capture")
        preinsert_events = [
            event for event in self._attempt.events
            if event["stage"] == "preinsert_reached" and event["value"] is True]
        if len(preinsert_events) != 1:
            raise ValueError("released-key label lacks the observed pre-insertion hold")
        if (preinsert_events[0]["evidence_refs"].get("preinsert_image") !=
                str(preinsert_root / "manifest.json")):
            metric = json.loads(Path(metric_record_path).read_text(
                encoding="utf-8"))
            handoff_ref = metric.get("axial_handoff", {})
            handoff_path = Path(handoff_ref.get("path", ""))
            if (not handoff_path.is_file() or
                    hashlib.sha256(handoff_path.read_bytes()).hexdigest() !=
                    handoff_ref.get("sha256")):
                raise ValueError("released-key label used another pre-insertion snapshot")
            from .guarded_axial_handoff import verify_guarded_axial_handoff
            handoff = verify_guarded_axial_handoff(handoff_path)
            if (handoff.get("schema") !=
                    "precision_insertion_same_trial_axial_handoff_v1" or
                    Path(handoff["final_preinsert_bundle_path"]).resolve() !=
                    preinsert_root):
                raise ValueError("released-key label used another pre-insertion snapshot")
        effective_depth = (self.mode.target_depth_m if target_depth_m is None
                           else float(target_depth_m))
        report = assess_released_insertion_checkpoint(
            attempt_id=self._attempt.attempt_id,
            candidate_id=self._attempt.candidate_id,
            target_depth_m=effective_depth,
            session_calibration_sha256=self.session_sha256,
            initial_key_bundle=initial_root,
            preinsert_bundle=preinsert_root, final_bundle=final_bundle,
            metric_record_path=metric_record_path,
            release_record_path=release_record_path,
            preinsert_reached_at_s=preinsert_events[0]["timestamp_s"],
            decision_timestamp_s=decision_timestamp_s, backend=backend,
            max_phase_skew_s=max_phase_skew_s,
            minimum_visual_views=minimum_visual_views,
            label_mode=label_mode, manual_annotation=manual_annotation,
            final_capture=final_capture,
            session_calibration_record=self.calibration.record)
        output = (self._attempt_dir / "released_insertion_assessments" /
                  f"{self._insertion_assessment_index:03d}")
        checkpoint = write_released_insertion_checkpoint(report, output)
        # The live producer has already bound frame identities, pixel hashes,
        # metric sources and the VLM result while constructing this report.
        # Replaying all saved PNGs here repeats the same work on the trial's
        # critical path. The full verifier remains available offline.
        metric = json.loads(Path(metric_record_path).read_text(encoding="utf-8"))
        sources = metric.get("source_records")
        if sources is None and metric.get("schema") == (
                "precision_insertion_stock_force_execution_v1"):
            metric_source = str(Path(metric_record_path).expanduser().resolve())
            sources = {name: {"path": metric_source} for name in (
                "key_depth", "alignment", "force_trace", "grasp_state")}
        if sources is None:
            raise ValueError("released insertion metric lacks evidence sources")
        refs = {
            "vlm_observation": str(checkpoint),
            "vlm_observation_sha256": hashlib.sha256(
                checkpoint.read_bytes()).hexdigest(),
            "key_depth": sources["key_depth"]["path"],
            "alignment": sources["alignment"]["path"],
            "force_trace": sources["force_trace"]["path"],
            "grasp_state": sources["grasp_state"]["path"],
            "guarded_execution": str(Path(metric_record_path).resolve()),
            "release_execution": str(Path(release_record_path).resolve()),
            "initial_key_image": str(
                initial_root / "evidence_manifest.json"),
            "preinsert_xy_source": str(preinsert_root / "manifest.json"),
            "final_clear_view": str(
                Path(final_bundle).expanduser().resolve() / "manifest.json"),
        }
        evidence = InsertionEvidence(**report["evidence"])
        if label_mode == "evidence_fused":
            self._record(lambda row: row.record_insertion_evidence(
                evidence, timestamp_s=decision_timestamp_s,
                evidence_refs=refs))
        else:
            self._record(lambda row: row.record_insertion_decision(
                evidence, label_mode=label_mode,
                manual_annotation=manual_annotation,
                timestamp_s=decision_timestamp_s, evidence_refs=refs))
        self._insertion_assessment_index += 1
        return report

    def prepare_observed_retry_insertion_label(
        self, *, replan: PostShiftArrivalReplan,
        previous: PostShiftInsertionPreflight,
        arrival: PostShiftArrivalCheckpoint,
        checkpoint: PostShiftCheckpoint,
        shift_plan: GroundedLateralPreflight,
        handoff_report_path: Path, execution_log_path: Path,
        preinsert_bundle: Path, final_bundle: Path,
        backend: ImageVLM, decision_timestamp_s: float,
        max_phase_skew_s: float, max_preinsert_age_s: float,
        max_final_observation_gap_s: float,
        minimum_visual_views: int = 2,
        depth_report_path: Path | None = None,
        depth_commissioning_path: Path | None = None,
        label_mode: str = "evidence_fused",
        manual_annotation: dict | None = None,
    ) -> dict:
        """Record a second insertion verdict only from this retry's new pixels.

        This cannot produce success from the external depth claim alone: the
        retry checkpoint masks unadmitted physical key-depth measurements.
        """
        from .retry_insertion_checkpoint import (
            assess_retry_insertion_checkpoint,
            verify_retry_insertion_checkpoint,
            write_retry_insertion_checkpoint,
        )
        if (self._attempt is None or self._attempt_dir is None or
                self.current_decision().action !=
                    "await_retry_execution_and_observation" or
                not self._attempt.events or
                self._attempt.events[-1].get("stage") != "xy_retry" or
                self._attempt.events[-1].get("value") !=
                    "grounded_continuous_xy" or
                self._attempt.labels["insertion_success"] is not False or
                replan.attempt_id != self._attempt.attempt_id or
                replan.candidate_id != self._attempt.candidate_id):
            raise ValueError("retry observation needs this pending XY attempt")
        self.verify_current_preflight_evidence()
        context = dict(
            expected=replan, previous=previous, arrival=arrival,
            checkpoint=checkpoint, shift_plan=shift_plan,
            mode=self.mode, shared_root=self.shared_root,
            calibration=self.calibration)
        report = assess_retry_insertion_checkpoint(
            execution_log_path=execution_log_path,
            handoff_report_path=handoff_report_path,
            **context, preinsert_bundle=preinsert_bundle,
            final_bundle=final_bundle,
            decision_timestamp_s=decision_timestamp_s, backend=backend,
            max_phase_skew_s=max_phase_skew_s,
            max_preinsert_age_s=max_preinsert_age_s,
            max_final_observation_gap_s=max_final_observation_gap_s,
            minimum_visual_views=minimum_visual_views,
            depth_report_path=depth_report_path,
            depth_commissioning_path=depth_commissioning_path,
            label_mode=label_mode,
            manual_annotation=manual_annotation)
        if (report["attempt_id"] != self._attempt.attempt_id or
                report["candidate_id"] != self._attempt.candidate_id or
                report["session_calibration_sha256"] !=
                    self.session_sha256 or
                report["target_depth_m"] != self.mode.target_depth_m or
                report["decision_timestamp_s"] !=
                    float(decision_timestamp_s)):
            raise ValueError("retry visual result differs from this attempt")
        output = (self._attempt_dir / "insertion_assessments" /
                  f"{self._insertion_assessment_index:03d}")
        path = write_retry_insertion_checkpoint(report, output)
        verify_retry_insertion_checkpoint(path, **context)
        metric = json.loads(Path(report["metric_record_path"]).read_text(
            encoding="utf-8"))
        sources = metric["source_records"]
        refs = {
            "vlm_observation": str(path),
            "vlm_observation_sha256": hashlib.sha256(
                path.read_bytes()).hexdigest(),
            "key_depth": (
                report["key_depth_admissibility"]["depth_report_path"]
                if report["key_depth_admissibility"]["status"] ==
                    "admitted_exposed_length_cad" else
                sources["key_depth"]["path"]),
            "alignment": sources["alignment"]["path"],
            "force_trace": sources["force_trace"]["path"],
            "grasp_state": sources["grasp_state"]["path"],
            "guarded_execution": report["metric_record_path"],
            "retry_execution_log": report["execution_log_path"],
            "retry_axial_handoff": report["handoff_report_path"],
        }
        evidence = InsertionEvidence(**report["evidence"])
        if (resolve_insertion_outcome(
                evidence, target_depth_m=self.mode.target_depth_m,
                label_mode=label_mode,
                manual_annotation=manual_annotation) != report["outcome"]):
            raise ValueError("retry label differs from observed checkpoint")
        if label_mode == "evidence_fused":
            self._record(lambda row: row.record_insertion_evidence(
                evidence, timestamp_s=decision_timestamp_s,
                evidence_refs=refs))
        else:
            self._record(lambda row: row.record_insertion_decision(
                evidence, label_mode=label_mode,
                manual_annotation=manual_annotation,
                timestamp_s=decision_timestamp_s,
                evidence_refs=refs))
        self._insertion_assessment_index += 1
        return report

    def record_retry(
        self, assessment: XYRetryAssessment,
        preflight: XYRetryPreflight, *, timestamp_s: float,
        evidence_refs: Mapping[str, str],
    ) -> AttemptRecord:
        if self.current_decision().action != "guarded_withdrawal_then_xy_assessment":
            raise ValueError("retry is not the next evidence gate")
        if (not isinstance(assessment, XYRetryAssessment) or
                assessment.status != "proposal_requires_live_preflight" or
                assessment.decision is None or
                not isinstance(preflight, XYRetryPreflight) or
                preflight.status != "sampled_retry_preflight_pass" or
                preflight.planning.sampled_planning_pass is not True or
                preflight.endpoint_screen.get("endpoint_pass") is not True):
            raise ValueError("retry needs a voted proposal and passing fresh preflight")
        assert self._attempt is not None
        if (tuple(preflight.candidate_key) !=
                tuple(self._attempt.candidate_id.split("/")) or
                preflight.choice_id != assessment.decision.choice_id or
                tuple(preflight.targets.xy_offset_socket_m) !=
                tuple(assessment.decision.offset_socket_m or ())):
            raise ValueError("retry preflight does not match the held grasp/XY vote")
        return self._record(lambda row: row.record_retry(
            assessment.decision, timestamp_s=timestamp_s,
            evidence_refs=evidence_refs))

    def prepare_observed_xy_retry(
        self, *, planner, held_key_observation: KeyPoseObservation,
        held_key_evidence_dir: Path, joint_sample, frames,
        intrinsics_full: Mapping, extrinsics_full: Mapping,
        frame_request_id: int, frame_ids: Mapping[str, int],
        acquisition_metadata: Mapping, backend,
        withdrawal_completed_at_s: float,
        withdrawal_evidence_path: Path,
        postlift_preflight_report_path: Path,
        decision_timestamp_s: float,
        limits: RetrySessionLimits,
    ) -> RetrySessionResult:
        """Persist a same-frame VLM assessment and fresh held-state replan.

        This consumes a caller-logged guarded withdrawal and never sends a
        robot command. Only a passing result records a pending 1 mm retry.
        """
        if (self.mode.family != "cylinder" or
                self.current_decision().action !=
                "guarded_withdrawal_then_xy_assessment" or
                self._attempt is None or self._preflight is None or
                self._attempt_dir is None):
            raise ValueError("retry requires an observed failed insertion")
        result = assess_and_plan_observed_xy_retry(
            planner=planner, mode=self.mode, shared_root=self.shared_root,
            calibration=self.calibration, catalog=self.catalog,
            trial=self._preflight, attempt=self._attempt,
            held_key_observation=held_key_observation,
            held_key_evidence_dir=held_key_evidence_dir,
            joint_sample=joint_sample, frames=frames,
            intrinsics_full=intrinsics_full,
            extrinsics_full=extrinsics_full,
            frame_request_id=frame_request_id, frame_ids=frame_ids,
            acquisition_metadata=acquisition_metadata, backend=backend,
            withdrawal_completed_at_s=withdrawal_completed_at_s,
            withdrawal_evidence_path=withdrawal_evidence_path,
            postlift_preflight_report_path=postlift_preflight_report_path,
            decision_timestamp_s=decision_timestamp_s, limits=limits)
        output = (self._attempt_dir / "xy_retry_assessments" /
                  f"{self._retry_assessment_index:03d}")
        write_retry_session_artifacts(result, frames, output)
        self._retry_assessment_index += 1
        if result.status == "ready_to_record_pending_retry":
            assert result.assessment is not None and result.preflight is not None
            completed_at_s = time.time()
            if completed_at_s < decision_timestamp_s:
                raise ValueError("retry planning completion predates VLM decision")
            self.record_retry(
                result.assessment, result.preflight,
                timestamp_s=completed_at_s,
                evidence_refs={
                    "axial_withdrawal": str(result.withdrawal_evidence_path),
                    "live_preflight": str(output / "preflight" / "report.json"),
                    "xy_vlm_vote": str(output / "report.json"),
                })
        return result

    def assess_observed_xy_retry_arrival(
        self, *, preflight: XYRetryPreflight,
        preflight_report_path: Path, transfer_execution_path: Path,
        raw_bundle: Path, joint_sample: LiveRobotState,
        backend: ImageVLM, max_capture_skew_s: float,
        max_joint_frame_skew_s: float,
        max_arm_hand_skew_s: float,
        max_hand_command_error_raw: float,
        max_arm_velocity_rad_s: float,
    ) -> ObservedRetryArrivalCheckpoint:
        """Save a new observed square-key hold after the 1 mm transfer."""
        if (self.current_decision().action !=
                "await_retry_execution_and_observation" or
                self._attempt is None or self._attempt_dir is None):
            raise ValueError("observed XY arrival needs a pending retry")
        result = assess_observed_retry_arrival(
            attempt=self._attempt, preflight=preflight,
            preflight_report_path=preflight_report_path,
            calibration=self.calibration, shared_root=self.shared_root,
            mode=self.mode, raw_bundle=raw_bundle,
            transfer_execution_path=transfer_execution_path,
            joint_sample=joint_sample, backend=backend,
            max_capture_skew_s=max_capture_skew_s,
            max_joint_frame_skew_s=max_joint_frame_skew_s,
            max_arm_hand_skew_s=max_arm_hand_skew_s,
            max_hand_command_error_raw=max_hand_command_error_raw,
            max_arm_velocity_rad_s=max_arm_velocity_rad_s)
        output = (self._attempt_dir / "observed_retry_arrivals" /
                  f"{sum(1 for _ in (self._attempt_dir / 'observed_retry_arrivals').glob('*')):03d}")
        write_observed_retry_arrival(result, output)
        return result

    def prepare_observed_xy_retry_axial_handoff(
        self, *, preflight: XYRetryPreflight,
        preflight_report_path: Path, arrival_report_path: Path,
        measured_start: LiveRobotState, decision_timestamp_s: float,
    ) -> Path:
        """Bind the corrected, observed square hold to its 20 mm stroke."""
        if (self.current_decision().action !=
                "await_retry_execution_and_observation" or
                self._attempt is None or self._attempt_dir is None):
            raise ValueError("XY retry axial handoff needs a pending attempt")
        root = self._attempt_dir / "observed_retry_axial_handoffs"
        output = root / f"{sum(1 for _ in root.glob('*')):03d}"
        return write_observed_retry_axial_handoff(
            attempt=self._attempt, preflight=preflight,
            preflight_report_path=preflight_report_path,
            arrival_report_path=arrival_report_path,
            measured_start=measured_start, mode=self.mode,
            session_calibration_sha256=self.session_sha256,
            decision_timestamp_s=decision_timestamp_s,
            output_dir=output)

    def prepare_unobserved_xy_diagnostic(
        self, *, joint_sample: LiveRobotState, frames,
        intrinsics_full: Mapping, extrinsics_full: Mapping,
        frame_request_id: int, frame_ids: Mapping[str, int],
        acquisition_metadata: Mapping, backend: ImageVLM,
        withdrawal_completed_at_s: float,
        withdrawal_evidence_path: Path,
        postlift_preflight_report_path: Path,
        decision_timestamp_s: float,
        limits: RetrySessionLimits,
    ) -> UnobservedXYDiagnostic:
        """Save unobserved-key VLM advice without recording an XY retry."""
        if (self.current_decision().action !=
                "guarded_withdrawal_then_xy_assessment" or
                self._attempt is None or self._preflight is None or
                self._attempt_dir is None):
            raise ValueError("XY diagnostic requires an observed failed insertion")
        result = assess_unobserved_xy_diagnostic(
            mode=self.mode, shared_root=self.shared_root,
            calibration=self.calibration, catalog=self.catalog,
            trial=self._preflight, attempt=self._attempt,
            joint_sample=joint_sample, frames=frames,
            intrinsics_full=intrinsics_full,
            extrinsics_full=extrinsics_full,
            frame_request_id=frame_request_id, frame_ids=frame_ids,
            acquisition_metadata=acquisition_metadata, backend=backend,
            withdrawal_completed_at_s=withdrawal_completed_at_s,
            withdrawal_evidence_path=withdrawal_evidence_path,
            postlift_preflight_report_path=postlift_preflight_report_path,
            decision_timestamp_s=decision_timestamp_s, limits=limits)
        output = (self._attempt_dir / "xy_retry_assessments" /
                  f"{self._retry_assessment_index:03d}")
        write_retry_session_artifacts(result, frames, output)
        self._retry_assessment_index += 1
        return result

    def prepare_grounded_xy_diagnostic(
        self, *, joint_sample: LiveRobotState, frames,
        intrinsics_full: Mapping, extrinsics_full: Mapping,
        frame_request_id: int, frame_ids: Mapping[str, int],
        acquisition_metadata: Mapping, backend: ImageVLM,
        withdrawal_completed_at_s: float,
        withdrawal_evidence_path: Path,
        postlift_preflight_report_path: Path,
        decision_timestamp_s: float, limits: RetrySessionLimits,
        alignment_limits: AlignmentLimits,
        axis_reference_key_z_m: float | None = None,
        roi_xyxy_by_camera: Mapping[str, tuple[int, int, int, int]] | None = None,
        square_translation_only: bool = False,
    ) -> GroundedXYDiagnostic:
        """Save camera-grounded, at-most-10-mm next-trial XY advice."""
        if (self.mode.family != "cylinder" or
                self.current_decision().action !=
                "guarded_withdrawal_then_xy_assessment" or
                self._attempt is None or self._preflight is None or
                self._attempt_dir is None):
            raise ValueError("grounded XY needs an observed failed insertion")
        result = assess_grounded_xy_diagnostic(
            mode=self.mode, shared_root=self.shared_root,
            calibration=self.calibration, catalog=self.catalog,
            trial=self._preflight, attempt=self._attempt,
            joint_sample=joint_sample, frames=frames,
            intrinsics_full=intrinsics_full,
            extrinsics_full=extrinsics_full,
            frame_request_id=frame_request_id, frame_ids=frame_ids,
            acquisition_metadata=acquisition_metadata, backend=backend,
            withdrawal_completed_at_s=withdrawal_completed_at_s,
            withdrawal_evidence_path=withdrawal_evidence_path,
            postlift_preflight_report_path=postlift_preflight_report_path,
            decision_timestamp_s=decision_timestamp_s, limits=limits,
            alignment_limits=alignment_limits,
            axis_reference_key_z_m=axis_reference_key_z_m,
            roi_xyxy_by_camera=roi_xyxy_by_camera,
            square_translation_only=square_translation_only,
            search_index=self._future_xy_corrections_used)
        output = (self._attempt_dir / "xy_retry_assessments" /
                  f"{self._retry_assessment_index:03d}")
        write_retry_session_artifacts(result, frames, output)
        self._retry_assessment_index += 1
        return result

    def prepare_saved_preinsert_xy_diagnostic(
        self, *, backend: ImageVLM, limits: RetrySessionLimits,
        alignment_limits: AlignmentLimits,
        axis_reference_key_z_m: float | None = None,
        roi_xyxy_by_camera: Mapping[str, tuple[int, int, int, int]] | None = None,
        square_translation_only: bool = False,
        xy_estimator: str = "vlm",
        sam_segmentor: object | None = None,
    ) -> PreinsertXYDiagnostic:
        """Reuse this attempt's pre-stroke raw snapshot for next-trial XY."""
        if (self.mode.family != "cylinder" or
                self.current_decision().action !=
                "assess_saved_preinsert_xy" or
                self._attempt is None or self._preflight is None or
                self._attempt_dir is None or self._preinsert_report_path is None or
                self._postlift_report_path is None):
            raise ValueError("saved preinsert XY needs this failed cylinder attempt")
        result = assess_saved_preinsert_xy_diagnostic(
            mode=self.mode, shared_root=self.shared_root,
            calibration=self.calibration, catalog=self.catalog,
            trial=self._preflight, attempt=self._attempt,
            preinsert_checkpoint_path=self._preinsert_report_path,
            postlift_preflight_report_path=self._postlift_report_path,
            backend=backend, limits=limits,
            alignment_limits=alignment_limits,
            axis_reference_key_z_m=axis_reference_key_z_m,
            roi_xyxy_by_camera=roi_xyxy_by_camera,
            square_translation_only=square_translation_only,
            search_index=self._future_xy_corrections_used,
            xy_estimator=xy_estimator,
            key_reference_dir=self._key_evidence_dir,
            sam_segmentor=sam_segmentor,
            mvgotrack_attempt_dir=(
                self._attempt_dir if xy_estimator == "mvgotrack" else None))
        output = (self._attempt_dir / "xy_retry_assessments" /
                  f"{self._retry_assessment_index:03d}")
        with timed("xy_retry.source_artifact_write", phase="evidence",
                   kind="io", selected_cameras=len(result.frame_binding)):
            write_saved_preinsert_xy_artifacts(result, output)
        self._retry_assessment_index += 1
        return result

    def record_next_trial_xy_advice(
        self, *, diagnostic: GroundedXYDiagnostic | PreinsertXYDiagnostic,
        diagnostic_report_path: Path, timestamp_s: float,
    ) -> AttemptRecord:
        """Queue source-labeled XY wrist advice for a new pickup only."""
        action = self.current_decision().action
        if (self.mode.family != "cylinder" or
                action not in {
                    "guarded_withdrawal_then_xy_assessment",
                    "assess_saved_preinsert_xy"} or
                self._attempt is None or self._attempt_dir is None or
                self._pending_next_trial_xy is not None or
                (self.max_xy_retries is not None and
                 self._future_xy_corrections_used >= self.max_xy_retries) or
                not isinstance(diagnostic, (
                    GroundedXYDiagnostic, PreinsertXYDiagnostic)) or
                diagnostic.status not in {
                    "diagnostic_metric_xy_correction",
                    "diagnostic_planar_xy_hypothesis",
                    "diagnostic_exploratory_xy_step"} or
                diagnostic.attempt_id != self._attempt.attempt_id or
                diagnostic.candidate_id != self._attempt.candidate_id or
                diagnostic.session_calibration_sha256 != self.session_sha256):
            raise ValueError("next-trial XY advice needs this failed held attempt")
        if ((action == "assess_saved_preinsert_xy" and
             not isinstance(diagnostic, PreinsertXYDiagnostic)) or
                (action == "guarded_withdrawal_then_xy_assessment" and
                 not isinstance(diagnostic, GroundedXYDiagnostic))):
            raise ValueError("XY diagnostic source does not match the active policy")
        source = Path(diagnostic_report_path).expanduser().resolve()
        expected = self._attempt_dir / "xy_retry_assessments"
        if source.parent.parent != expected or not source.is_file():
            raise ValueError("next-trial advice needs this attempt's saved diagnostic")
        saved = json.loads(source.read_text(encoding="utf-8"))
        current = diagnostic.to_record()
        if any(saved.get(key) != value for key, value in current.items()):
            raise ValueError("saved multi-view diagnostic differs from advice")
        increment = diagnostic.alignment.get("bounded_xy_increment_socket_m")
        inliers = diagnostic.alignment.get("inlier_cameras")
        source_kind = diagnostic.alignment.get("xy_source")
        expected_sources = {
            "diagnostic_metric_xy_correction": {
                "multiview_tip_and_axis",
                "multiview_tip_xy_vertical_axis_assumption",
                "mvgotrack_6d_pose",
                # Compatibility with reports written before axis evidence
                # stopped overwriting the underlying XY source.
                "sam3_tip_plus_independent_shaft_axis"},
            "diagnostic_planar_xy_hypothesis": {
                "single_view_nominal_tip_height_plane",
                "robust_multiview_nominal_tip_height_plane",
                "sam3_tip_plus_independent_shaft_axis"},
            "diagnostic_exploratory_xy_step": {
                "no_metric_measurement_exploratory_search"},
        }
        if (not isinstance(increment, list) or len(increment) != 2 or
                not isinstance(inliers, list) or
                source_kind not in expected_sources[diagnostic.status] or
                diagnostic.alignment.get("status") != diagnostic.status or
                (diagnostic.status == "diagnostic_exploratory_xy_step" and
                 len(inliers) != 0) or
                (diagnostic.status == "diagnostic_planar_xy_hypothesis" and
                 len(inliers) < 1) or
                (diagnostic.status == "diagnostic_metric_xy_correction" and
                 len(inliers) < 2)):
            raise ValueError("grounded diagnostic status and XY source disagree")
        correction = tuple(float(value) for value in increment)
        applied_step = tuple(self.xy_update_weight * value for value in correction)
        prior = self._attempt.wrist_correction_socket_m
        cumulative = tuple(a + b for a, b in zip(prior, applied_step))
        if math.hypot(*applied_step) > NEXT_TRIAL_XY_MAX_STEP_M + 1e-12:
            raise ValueError("weighted next-trial XY step exceeds 10 mm")
        cameras = tuple(inliers)
        snapshot = self._record(lambda row: row.record_next_trial_xy_advice(
            increment_socket_xy_m=correction,
            update_weight=self.xy_update_weight,
            applied_step_socket_xy_m=applied_step,
            next_wrist_correction_socket_m=cumulative,
            advice_kind=diagnostic.status,
            supporting_cameras=cameras, timestamp_s=timestamp_s,
            evidence_refs=(
                {"preinsert_snapshot": str(
                    diagnostic.preinsert_checkpoint_path),
                 "grounded_xy": str(source)}
                if isinstance(diagnostic, PreinsertXYDiagnostic) else
                {"axial_withdrawal": str(
                    diagnostic.withdrawal_evidence_path),
                 "grounded_xy": str(source)})))
        advice = {
            "schema": "precision_insertion_next_trial_xy_v1",
            "source_attempt_id": snapshot.attempt_id,
            "candidate_id": snapshot.candidate_id,
            "tabletop_pose_stem": snapshot.tabletop_pose_stem,
            "advice_kind": diagnostic.status,
            "xy_source": source_kind,
            "supporting_cameras": list(cameras),
            "increment_socket_xy_m": list(correction),
            "update_weight": self.xy_update_weight,
            "applied_step_socket_xy_m": list(applied_step),
            "prior_wrist_correction_socket_m": list(prior),
            "next_wrist_correction_socket_m": list(cumulative),
            "diagnostic_report_path": str(source),
            "diagnostic_report_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "session_calibration_sha256": self.session_sha256,
            "catalog_sha256": self.catalog_sha256,
            "scope": "next_physical_attempt_wrist_command_only",
        }
        self._write_exclusive(self._attempt_dir / "next_trial_xy_advice.json",
                              advice)
        self._pending_next_trial_xy = advice
        self._future_xy_corrections_used += 1
        return snapshot

    def prepare_grounded_lateral_hold_preflight(
        self, *, planner, diagnostic: GroundedXYDiagnostic,
        diagnostic_report_path: Path, joint_sample: LiveRobotState,
        decision_timestamp_s: float, limits: RetrySessionLimits,
        max_hold_joint_drift_rad: float,
        max_grounded_tip_error_m: float,
        max_grounded_axis_error_deg: float,
        max_path_deviation_m: float,
        max_hold_height_deviation_m: float,
        max_hold_rotation_deg: float,
        observed_bounds: SurfaceDeviationBounds | None = None,
    ) -> GroundedLateralPreflight:
        """Save a source-bound first hold-shift plan, never a robot retry."""
        if (self.current_decision().action !=
                "guarded_withdrawal_then_xy_assessment" or
                self._attempt is None or self._preflight is None or
                self._attempt_dir is None or
                self._postlift_report_path is None):
            raise ValueError("lateral hold preflight needs a failed held insertion")
        source = Path(diagnostic_report_path).expanduser().resolve()
        assessments = (self._attempt_dir / "xy_retry_assessments").resolve()
        if (source.parent.parent != assessments or
                source.name != "report.json" or
                source in self._lateral_used_diagnostic_reports or
                diagnostic.postlift_preflight_path.resolve() !=
                self._postlift_report_path.resolve()):
            raise ValueError(
                "lateral diagnostic is not from this attempt or was already used")
        result = plan_grounded_lateral_from_withdrawal(
            planner=planner, mode=self.mode, shared_root=self.shared_root,
            calibration=self.calibration, catalog=self.catalog,
            trial=self._preflight, attempt=self._attempt,
            diagnostic=diagnostic, diagnostic_report_path=source,
            joint_sample=joint_sample,
            decision_timestamp_s=decision_timestamp_s, limits=limits,
            max_hold_joint_drift_rad=max_hold_joint_drift_rad,
            max_grounded_tip_error_m=max_grounded_tip_error_m,
            max_grounded_axis_error_deg=max_grounded_axis_error_deg,
            max_path_deviation_m=max_path_deviation_m,
            max_hold_height_deviation_m=max_hold_height_deviation_m,
            max_hold_rotation_deg=max_hold_rotation_deg,
            observed_bounds=observed_bounds)
        output = (self._attempt_dir / "lateral_hold_preflights" /
                  f"{self._lateral_preflight_index:03d}")
        write_grounded_lateral_preflight(result, output)
        self._lateral_preflight_index += 1
        self._lateral_used_diagnostic_reports.add(source)
        return result

    def assess_postshift_lateral_alignment(
        self, *, plan: GroundedLateralPreflight,
        plan_report_path: Path, execution_log_path: Path,
        capture_dir: Path, joint_sample: LiveRobotState,
        decision_timestamp_s: float, planner,
        intrinsics_full: Mapping, extrinsics_full: Mapping,
        backend: ImageVLM, alignment_limits: AlignmentLimits,
        max_capture_skew_s: float,
        max_execution_observation_gap_s: float,
        max_frame_age_s: float, max_joint_frame_skew_s: float,
        max_arm_hand_skew_s: float,
        max_hand_command_error_raw: float,
        max_arm_velocity_rad_s: float,
        max_joint_goal_error_rad: float,
        max_goal_translation_error_m: float,
        max_goal_rotation_error_deg: float,
        max_visual_lateral_error_m: float,
        max_visual_axis_tilt_deg: float,
        max_grounded_tip_error_m: float,
    ) -> PostShiftCheckpoint:
        """Reobserve a logged shift without recording insertion success."""
        if (self.current_decision().action !=
                "guarded_withdrawal_then_xy_assessment" or
                self._attempt is None or self._attempt_dir is None or
                plan.attempt_id != self._attempt.attempt_id or
                plan.candidate_id != self._attempt.candidate_id):
            raise ValueError("post-shift check needs the same failed held attempt")
        source = Path(plan_report_path).expanduser().resolve()
        expected_parent = (self._attempt_dir /
                           "lateral_hold_preflights").resolve()
        capture = Path(capture_dir).expanduser().resolve()
        if (source.parent.parent != expected_parent or
                source.name != "report.json" or
                plan.diagnostic_report_path.resolve() not in
                self._lateral_used_diagnostic_reports or
                capture in self._postshift_used_capture_dirs):
            raise ValueError("post-shift plan/capture is not a new session event")
        result = assess_postshift_alignment(
            plan=plan, plan_report_path=source,
            execution_log_path=execution_log_path, capture_dir=capture,
            joint_sample=joint_sample,
            decision_timestamp_s=decision_timestamp_s,
            mode=self.mode, shared_root=self.shared_root,
            calibration=self.calibration, planner=planner,
            intrinsics_full=intrinsics_full,
            extrinsics_full=extrinsics_full,
            backend=backend, alignment_limits=alignment_limits,
            max_capture_skew_s=max_capture_skew_s,
            max_execution_observation_gap_s=(
                max_execution_observation_gap_s),
            max_frame_age_s=max_frame_age_s,
            max_joint_frame_skew_s=max_joint_frame_skew_s,
            max_arm_hand_skew_s=max_arm_hand_skew_s,
            max_hand_command_error_raw=max_hand_command_error_raw,
            max_arm_velocity_rad_s=max_arm_velocity_rad_s,
            max_joint_goal_error_rad=max_joint_goal_error_rad,
            max_goal_translation_error_m=max_goal_translation_error_m,
            max_goal_rotation_error_deg=max_goal_rotation_error_deg,
            max_visual_lateral_error_m=max_visual_lateral_error_m,
            max_visual_axis_tilt_deg=max_visual_axis_tilt_deg,
            max_grounded_tip_error_m=max_grounded_tip_error_m)
        output = (self._attempt_dir / "postshift_checkpoints" /
                  f"{self._postshift_checkpoint_index:03d}")
        write_postshift_checkpoint(result, output)
        self._postshift_checkpoint_index += 1
        self._postshift_used_capture_dirs.add(capture)
        self._postshift_saved_reports.add((output / "report.json").resolve())
        return result

    def prepare_postshift_insertion_preflight(
        self, *, planner, shift_plan: GroundedLateralPreflight,
        checkpoint: PostShiftCheckpoint,
        checkpoint_report_path: Path, bounds: SurfaceDeviationBounds,
        max_visual_tip_error_m: float,
        max_visual_axis_error_deg: float,
        max_axis_prior_residual_deg: float,
        max_hold_height_delta_m: float,
        max_preinsert_hand_rotation_deg: float,
    ) -> PostShiftInsertionPreflight:
        """Save a new 20 mm endpoint/path audit, never an insertion command."""
        if (self.current_decision().action !=
                "guarded_withdrawal_then_xy_assessment" or
                self._attempt is None or self._preflight is None or
                self._attempt_dir is None or
                checkpoint.attempt_id != self._attempt.attempt_id or
                checkpoint.candidate_id != self._attempt.candidate_id or
                shift_plan.attempt_id != self._attempt.attempt_id or
                shift_plan.candidate_id != self._attempt.candidate_id):
            raise ValueError("post-shift 20 mm plan needs this failed held attempt")
        source = Path(checkpoint_report_path).expanduser().resolve()
        expected_parent = (self._attempt_dir /
                           "postshift_checkpoints").resolve()
        if (source.parent.parent != expected_parent or
                source.name != "report.json" or
                source not in self._postshift_saved_reports or
                source in self._postshift_20mm_used_reports or
                checkpoint.capture_dir.resolve() not in
                self._postshift_used_capture_dirs):
            raise ValueError("post-shift 20 mm source is not a new session checkpoint")
        self.verify_current_preflight_evidence()
        result = plan_postshift_insertion_preflight(
            planner=planner, mode=self.mode, shared_root=self.shared_root,
            calibration=self.calibration, catalog=self.catalog,
            trial=self._preflight, attempt=self._attempt,
            shift_plan=shift_plan, checkpoint=checkpoint,
            checkpoint_report_path=source, bounds=bounds,
            max_visual_tip_error_m=max_visual_tip_error_m,
            max_visual_axis_error_deg=max_visual_axis_error_deg,
            max_axis_prior_residual_deg=max_axis_prior_residual_deg,
            max_hold_height_delta_m=max_hold_height_delta_m,
            max_preinsert_hand_rotation_deg=(
                max_preinsert_hand_rotation_deg))
        output = (self._attempt_dir / "postshift_20mm_preflights" /
                  f"{self._postshift_20mm_index:03d}")
        write_postshift_insertion_preflight(result, output)
        verify_postshift_insertion_preflight(
            output / "report.json", expected=result,
            checkpoint=checkpoint, shift_plan=shift_plan,
            mode=self.mode, shared_root=self.shared_root,
            calibration=self.calibration)
        self._postshift_20mm_used_reports.add(source)
        self._postshift_20mm_index += 1
        return result

    def prepare_postshift_path_handoff(
        self, *, preflight: PostShiftInsertionPreflight,
        preflight_report_path: Path, checkpoint: PostShiftCheckpoint,
        shift_plan: GroundedLateralPreflight,
        measured_start: LiveRobotState, decision_timestamp_s: float,
        max_state_age_s: float, max_start_joint_error_rad: float,
        max_hand_drift_raw: float, max_arm_hand_skew_s: float,
        max_hand_command_error_raw: float, max_arm_velocity_rad_s: float,
    ) -> Path:
        """Save a transfer-then-axial packet; never authorize either motion."""
        if (self.current_decision().action !=
                "guarded_withdrawal_then_xy_assessment" or
                self._attempt is None or self._attempt_dir is None or
                preflight.attempt_id != self._attempt.attempt_id or
                preflight.candidate_id != self._attempt.candidate_id or
                preflight.status != "sampled_postshift_20mm_preflight_pass"):
            raise ValueError("post-shift handoff needs this passing held retry")
        source = Path(preflight_report_path).expanduser().resolve()
        expected_root = (self._attempt_dir /
                         "postshift_20mm_preflights").resolve()
        if (source.parent.parent != expected_root or
                source.name != "report.json" or
                source in self._postshift_handoff_used_reports or
                preflight.postshift_report_path.resolve() not in
                self._postshift_20mm_used_reports):
            raise ValueError("post-shift handoff source is not this attempt's new plan")
        self.verify_current_preflight_evidence()
        output = (self._attempt_dir / "postshift_path_handoffs" /
                  f"{self._postshift_handoff_index:03d}")
        kwargs = dict(
            preflight_report_path=source, expected=preflight,
            checkpoint=checkpoint, shift_plan=shift_plan,
            mode=self.mode, shared_root=self.shared_root,
            calibration=self.calibration,
            measured_start=measured_start,
            decision_timestamp_s=decision_timestamp_s,
            max_state_age_s=max_state_age_s,
            max_start_joint_error_rad=max_start_joint_error_rad,
            max_hand_drift_raw=max_hand_drift_raw,
            max_arm_hand_skew_s=max_arm_hand_skew_s,
            max_hand_command_error_raw=max_hand_command_error_raw,
            max_arm_velocity_rad_s=max_arm_velocity_rad_s)
        path = write_postshift_path_handoff(output_dir=output, **kwargs)
        verify_postshift_path_handoff(
            path, expected=preflight, checkpoint=checkpoint,
            shift_plan=shift_plan, mode=self.mode,
            shared_root=self.shared_root, calibration=self.calibration)
        self._postshift_handoff_used_reports.add(source)
        self._postshift_handoff_index += 1
        self._postshift_saved_handoffs.add(path.resolve())
        return path

    def assess_postshift_transfer_arrival(
        self, *, preflight: PostShiftInsertionPreflight,
        checkpoint: PostShiftCheckpoint,
        shift_plan: GroundedLateralPreflight,
        handoff_report_path: Path, transfer_execution_path: Path,
        capture_dir: Path, joint_sample: LiveRobotState,
        decision_timestamp_s: float, planner,
        intrinsics_full: Mapping, extrinsics_full: Mapping,
        backend: ImageVLM, alignment_limits: AlignmentLimits,
        max_capture_skew_s: float,
        max_execution_observation_gap_s: float,
        max_frame_age_s: float, max_joint_frame_skew_s: float,
        max_arm_hand_skew_s: float,
        max_hand_command_error_raw: float,
        max_arm_velocity_rad_s: float,
        max_joint_goal_error_rad: float,
        max_goal_translation_error_m: float,
        max_goal_rotation_error_deg: float,
        max_visual_lateral_error_m: float,
        max_visual_axis_tilt_deg: float,
        max_grounded_tip_error_m: float,
    ) -> PostShiftArrivalCheckpoint:
        """Save new metric camera/joint evidence after retry transfer."""
        from .postshift_arrival_checkpoint import (
            assess_postshift_arrival, verify_postshift_arrival_checkpoint,
            write_postshift_arrival_checkpoint,
        )
        if (self.current_decision().action !=
                "guarded_withdrawal_then_xy_assessment" or
                self._attempt is None or self._attempt_dir is None or
                preflight.attempt_id != self._attempt.attempt_id or
                preflight.candidate_id != self._attempt.candidate_id):
            raise ValueError("post-shift arrival needs this failed held attempt")
        handoff = Path(handoff_report_path).expanduser().resolve()
        capture = Path(capture_dir).expanduser().resolve()
        transfer = Path(transfer_execution_path).expanduser().resolve()
        if (handoff not in self._postshift_saved_handoffs or
                capture in self._postshift_arrival_used_capture_dirs or
                capture in self._postshift_used_capture_dirs or
                transfer.parent.parent !=
                    (self._attempt_dir / "postshift_transfer_executions").resolve() or
                transfer.parent.name != handoff.parent.name):
            raise ValueError("post-shift arrival source is not a new session event")
        self.verify_current_preflight_evidence()
        result = assess_postshift_arrival(
            preflight=preflight, checkpoint=checkpoint,
            shift_plan=shift_plan, handoff_report_path=handoff,
            transfer_execution_path=transfer, capture_dir=capture,
            joint_sample=joint_sample, decision_timestamp_s=decision_timestamp_s,
            planner=planner, mode=self.mode, shared_root=self.shared_root,
            calibration=self.calibration,
            intrinsics_full=intrinsics_full,
            extrinsics_full=extrinsics_full, backend=backend,
            alignment_limits=alignment_limits,
            max_capture_skew_s=max_capture_skew_s,
            max_execution_observation_gap_s=max_execution_observation_gap_s,
            max_frame_age_s=max_frame_age_s,
            max_joint_frame_skew_s=max_joint_frame_skew_s,
            max_arm_hand_skew_s=max_arm_hand_skew_s,
            max_hand_command_error_raw=max_hand_command_error_raw,
            max_arm_velocity_rad_s=max_arm_velocity_rad_s,
            max_joint_goal_error_rad=max_joint_goal_error_rad,
            max_goal_translation_error_m=max_goal_translation_error_m,
            max_goal_rotation_error_deg=max_goal_rotation_error_deg,
            max_visual_lateral_error_m=max_visual_lateral_error_m,
            max_visual_axis_tilt_deg=max_visual_axis_tilt_deg,
            max_grounded_tip_error_m=max_grounded_tip_error_m)
        output = (self._attempt_dir / "postshift_arrival_checkpoints" /
                  f"{self._postshift_arrival_index:03d}")
        path = write_postshift_arrival_checkpoint(result, output)
        verify_postshift_arrival_checkpoint(
            result, path, preflight=preflight, checkpoint=checkpoint,
            shift_plan=shift_plan, mode=self.mode,
            shared_root=self.shared_root, calibration=self.calibration)
        self._postshift_arrival_used_capture_dirs.add(capture)
        self._postshift_arrival_saved_reports.add(path.resolve())
        self._postshift_arrival_index += 1
        return result

    def prepare_postshift_arrival_axial_replan(
        self, *, planner, previous: PostShiftInsertionPreflight,
        previous_report_path: Path, arrival: PostShiftArrivalCheckpoint,
        arrival_report_path: Path, checkpoint: PostShiftCheckpoint,
        shift_plan: GroundedLateralPreflight,
        bounds: SurfaceDeviationBounds,
        max_visual_tip_error_m: float,
        max_visual_axis_error_deg: float,
        max_axis_prior_residual_deg: float,
    ) -> PostShiftArrivalReplan:
        """Re-screen fresh arrival and plan axial only, without motion."""
        from .postshift_arrival_replan import (
            plan_postshift_arrival_axial,
            verify_postshift_arrival_replan,
            write_postshift_arrival_replan,
        )
        if (self.current_decision().action !=
                "guarded_withdrawal_then_xy_assessment" or
                self._attempt is None or self._preflight is None or
                self._attempt_dir is None or
                arrival.attempt_id != self._attempt.attempt_id or
                arrival.candidate_id != self._attempt.candidate_id):
            raise ValueError("arrival axial replan needs this failed held attempt")
        source = Path(arrival_report_path).expanduser().resolve()
        prior = Path(previous_report_path).expanduser().resolve()
        if (source not in self._postshift_arrival_saved_reports or
                source in self._postshift_arrival_replan_used_reports or
                source.parent.parent !=
                    (self._attempt_dir /
                     "postshift_arrival_checkpoints").resolve() or
                prior.parent.parent !=
                    (self._attempt_dir /
                     "postshift_20mm_preflights").resolve() or
                arrival.capture_dir.resolve() not in
                    self._postshift_arrival_used_capture_dirs):
            raise ValueError("arrival replan source is not a new session event")
        self.verify_current_preflight_evidence()
        result = plan_postshift_arrival_axial(
            planner=planner, mode=self.mode, shared_root=self.shared_root,
            calibration=self.calibration, trial=self._preflight,
            previous=previous, previous_report_path=prior,
            arrival=arrival, arrival_report_path=source,
            checkpoint=checkpoint, shift_plan=shift_plan,
            bounds=bounds,
            max_visual_tip_error_m=max_visual_tip_error_m,
            max_visual_axis_error_deg=max_visual_axis_error_deg,
            max_axis_prior_residual_deg=max_axis_prior_residual_deg)
        output = (self._attempt_dir / "postshift_arrival_axial_replans" /
                  f"{self._postshift_arrival_replan_index:03d}")
        path = write_postshift_arrival_replan(result, output)
        verify_postshift_arrival_replan(
            path, expected=result, previous=previous, arrival=arrival,
            checkpoint=checkpoint, shift_plan=shift_plan,
            mode=self.mode, shared_root=self.shared_root,
            calibration=self.calibration)
        self._postshift_arrival_replan_used_reports.add(source)
        self._postshift_arrival_replan_saved_reports.add(path.resolve())
        self._postshift_arrival_replan_index += 1
        return result

    def record_grounded_xy_retry(
        self, *, replan: PostShiftArrivalReplan, replan_report_path: Path,
        previous: PostShiftInsertionPreflight,
        arrival: PostShiftArrivalCheckpoint,
        checkpoint: PostShiftCheckpoint,
        shift_plan: GroundedLateralPreflight,
        shift_plan_report_path: Path,
        timestamp_s: float,
    ) -> AttemptRecord:
        """Commit a completed continuous XY shift as pending retry evidence.

        This is the event-level counterpart to the existing cardinal-vote
        ``record_retry``. It never commands a robot or labels insertion.
        """
        from .postshift_arrival_replan import verify_postshift_arrival_replan
        if (self.current_decision().action !=
                "guarded_withdrawal_then_xy_assessment" or
                self._attempt is None or self._attempt_dir is None or
                self.mode.family not in {"cylinder", "square"} or
                replan.status != "sampled_arrival_20mm_axial_preflight_pass" or
                replan.attempt_id != self._attempt.attempt_id or
                replan.candidate_id != self._attempt.candidate_id or
                shift_plan.attempt_id != self._attempt.attempt_id or
                shift_plan.candidate_id != self._attempt.candidate_id or
                arrival.attempt_id != self._attempt.attempt_id or
                arrival.candidate_id != self._attempt.candidate_id):
            raise ValueError("grounded retry needs this failed held attempt")
        report = Path(replan_report_path).expanduser().resolve()
        shift = Path(shift_plan_report_path).expanduser().resolve()
        if (report not in self._postshift_arrival_replan_saved_reports or
                report in self._postshift_arrival_replan_committed_reports or
                report.parent.parent !=
                    (self._attempt_dir /
                     "postshift_arrival_axial_replans").resolve() or
                shift.parent.parent !=
                    (self._attempt_dir / "lateral_hold_preflights").resolve() or
                replan.arrival_report_path.resolve() not in
                    self._postshift_arrival_replan_used_reports or
                checkpoint.lateral_preflight_report_path.resolve() != shift or
                replan.arrival_report_path.resolve() not in
                    self._postshift_arrival_saved_reports):
            raise ValueError("grounded retry source is not this session's path")
        self.verify_current_preflight_evidence()
        verify_grounded_lateral_preflight(shift_plan, shift)
        verify_postshift_arrival_replan(
            report, expected=replan, previous=previous,
            arrival=arrival, checkpoint=checkpoint,
            shift_plan=shift_plan, mode=self.mode,
            shared_root=self.shared_root, calibration=self.calibration)
        if (not math.isfinite(float(timestamp_s)) or
                timestamp_s <= arrival.decision_timestamp_s):
            raise ValueError("grounded retry needs a fresh source-bound decision")
        diagnostic = json.loads(
            shift_plan.diagnostic_report_path.read_text(encoding="utf-8"))
        inliers = diagnostic.get("alignment", {}).get("inlier_cameras")
        increment = tuple(float(value) for value in
                          shift_plan.lateral.increment_socket_xy_m)
        if (not isinstance(inliers, list) or
                len(set(inliers)) < 2 or
                not np.allclose(
                    diagnostic["alignment"]["bounded_xy_increment_socket_m"],
                    increment, atol=1e-10, rtol=0)):
            raise ValueError("grounded retry differs from multiview correction")
        refs = {
            "axial_withdrawal": str(shift_plan.withdrawal_evidence_path),
            "grounded_xy": str(shift_plan.diagnostic_report_path),
            "lateral_preflight": str(shift),
            "lateral_execution": str(checkpoint.lateral_execution_path),
            "postshift_arrival": str(replan.arrival_report_path),
            "arrival_axial_preflight": str(report),
        }
        updated = self._record(lambda row: row.record_grounded_retry(
            increment_socket_xy_m=increment,
            supporting_cameras=tuple(inliers),
            timestamp_s=timestamp_s, evidence_refs=refs))
        self._postshift_arrival_replan_committed_reports.add(report)
        return updated

    def record_xy_retry_unavailable(
        self, *, reason: str, retry_assessment_path: Path,
        timestamp_s: float,
    ) -> AttemptRecord:
        """Route an unusable saved-snapshot estimate to released-key recovery."""
        if (self.current_decision().action not in {
                "guarded_withdrawal_then_xy_assessment",
                "assess_saved_preinsert_xy"} or
                self._attempt is None or self._attempt_dir is None):
            raise ValueError("no failed insertion awaits XY assessment")
        source = Path(retry_assessment_path).expanduser().resolve()
        if (not source.is_file() or
                not source.is_relative_to(self._attempt_dir.resolve())):
            raise ValueError("retry assessment is not saved in this attempt")
        return self._record(lambda row: row.record_xy_retry_unavailable(
            reason=reason, timestamp_s=timestamp_s,
            evidence_refs={"retry_assessment": str(source)}))

    def prepare_retry_axial_handoff(
        self, *, replan: PostShiftArrivalReplan,
        replan_report_path: Path,
        previous: PostShiftInsertionPreflight,
        arrival: PostShiftArrivalCheckpoint,
        checkpoint: PostShiftCheckpoint,
        shift_plan: GroundedLateralPreflight,
        measured_start: LiveRobotState, decision_timestamp_s: float,
        max_state_age_s: float, max_arrival_age_s: float,
        max_start_joint_error_rad: float, max_hand_drift_raw: float,
        max_arm_hand_skew_s: float,
        max_hand_command_error_raw: float,
        max_arm_velocity_rad_s: float,
    ) -> Path:
        """Bind the recorded metric retry to its new axial-only path."""
        from .retry_axial_handoff import (
            prepare_retry_axial_handoff as write_retry_axial_handoff,
            verify_retry_axial_handoff,
        )
        if (self.current_decision().action !=
                "await_retry_execution_and_observation" or
                self._attempt is None or self._attempt_dir is None or
                replan.status != "sampled_arrival_20mm_axial_preflight_pass" or
                replan.attempt_id != self._attempt.attempt_id or
                replan.candidate_id != self._attempt.candidate_id):
            raise ValueError("retry handoff needs this pending grounded attempt")
        source = Path(replan_report_path).expanduser().resolve()
        pending_state = (self._attempt_dir /
                         f"state_{self._attempt_index:03d}.json").resolve()
        if (source not in self._postshift_arrival_replan_committed_reports or
                source in self._retry_axial_handoff_used_reports or
                source.parent.parent !=
                    (self._attempt_dir /
                     "postshift_arrival_axial_replans").resolve() or
                not pending_state.is_file() or
                not self._attempt.events or
                self._attempt.events[-1].get("evidence_refs", {}).get(
                    "arrival_axial_preflight") != str(source)):
            raise ValueError("retry handoff source is not the pending XY event")
        self.verify_current_preflight_evidence()
        output = (self._attempt_dir / "retry_guarded_axial_handoffs" /
                  f"{self._retry_axial_handoff_index:03d}")
        kwargs = dict(
            replan_report_path=source, expected=replan,
            previous=previous, arrival=arrival,
            checkpoint=checkpoint, shift_plan=shift_plan,
            pending_state_path=pending_state, mode=self.mode,
            shared_root=self.shared_root, calibration=self.calibration,
            measured_start=measured_start,
            decision_timestamp_s=decision_timestamp_s,
            max_state_age_s=max_state_age_s,
            max_arrival_age_s=max_arrival_age_s,
            max_start_joint_error_rad=max_start_joint_error_rad,
            max_hand_drift_raw=max_hand_drift_raw,
            max_arm_hand_skew_s=max_arm_hand_skew_s,
            max_hand_command_error_raw=max_hand_command_error_raw,
            max_arm_velocity_rad_s=max_arm_velocity_rad_s)
        path = write_retry_axial_handoff(output_dir=output, **kwargs)
        verify_retry_axial_handoff(
            path, expected=replan, previous=previous, arrival=arrival,
            checkpoint=checkpoint, shift_plan=shift_plan,
            mode=self.mode, shared_root=self.shared_root,
            calibration=self.calibration)
        self._retry_axial_handoff_used_reports.add(source)
        self._retry_axial_handoff_index += 1
        return path

    def record_failure(
        self, code: str, *, timestamp_s: float,
        evidence_refs: Mapping[str, str],
    ) -> AttemptRecord:
        return self._record(lambda row: row.record_failure(
            code, timestamp_s=timestamp_s, evidence_refs=evidence_refs))
