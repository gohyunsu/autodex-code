"""Concrete non-motion handlers for a frozen session's key-planning phase.

The AutoDex camera session, FoundPose capture and v8 planner already have
owners. This adapter only passes the *same* live session and exposure-time
robot state between them; it does not implement another grasp selector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping
from uuid import uuid4

from .action_loop import ActionHandler
from .calibration import validate_session_camera_calibration
from .checkpoint_camera import capture_snapshot_checkpoint_frames
from .live_key_trial import (
    ObservedLiveKey, PreparedLiveKeyTrial, prepare_next_live_key,
)
from .session_policy import SessionDecision
from .prompt_contract import reject_incorrect_object_color
from .timing_profile import timed
from .campaign_key_normalization import RecaptureKeyAfterCampaignPlacement


def _new_capture_id() -> str:
    return f"key_{uuid4().hex}"


_CONTINUATION_PARAMETERS = frozenset({
    "max_arm_hand_skew_s", "max_hand_command_error_raw",
    "max_arm_velocity_rad_s", "max_key_state_skew_s",
    "max_pose_error_deg", "axial_waypoint_step_m",
})
_OWNED_CAPTURE_PARAMETERS = frozenset({
    "runner", "init_orchestrator", "acquisition_metadata_for_request",
    "state_for_observation", "capture_root", "key_evidence_dir",
    "capture_id", "calibrated_camera_ids", "intrinsics_full",
    "extrinsics_full", "image_hw", "key_prompt", "view_limits",
    "planner", "limits", "before_pose_admission", "before_preflight",
    "on_observation",
})


@dataclass
class LiveKeyPlanningHandlers:
    """Bind fresh/same-capture v8 planning to one open camera session.

    ``key_parameters`` are the keyword-only thresholds accepted by
    ``prepare_next_live_key`` other than arguments this adapter supplies.
    The caller must keep its measured-feedback sampler running across each
    camera exposure and supply that sampler's ``state_for_observation``.
    """

    live: object
    planner: object
    state_for_observation: Callable
    limits: object
    key_prompt: str
    key_parameters: Mapping[str, object]
    before_pose_admission: Callable[[], None] | None = None
    before_preflight: Callable[[], None] | None = None
    on_observed: Callable[[ObservedLiveKey], None] | None = None
    on_prepared: Callable[[PreparedLiveKeyTrial], None] | None = None
    capture_id_factory: Callable[[], str] = _new_capture_id
    latest: PreparedLiveKeyTrial | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if (not callable(self.state_for_observation) or
                not callable(self.capture_id_factory) or
                (self.before_pose_admission is not None and
                 not callable(self.before_pose_admission)) or
                (self.before_preflight is not None and
                 not callable(self.before_preflight)) or
                (self.on_observed is not None and
                 not callable(self.on_observed)) or
                (self.on_prepared is not None and
                 not callable(self.on_prepared)) or
                not isinstance(self.key_prompt, str) or
                not self.key_prompt.strip() or
                not isinstance(self.key_parameters, Mapping)):
            raise TypeError("key planning needs feedback, IDs, prompt and parameters")
        reject_incorrect_object_color(self.key_prompt)
        if not callable(getattr(getattr(self.live, "clear_view", None),
                                "before_key_capture", None)) or not callable(
                getattr(self.live.clear_view, "verify_state", None)):
            raise TypeError("key planning needs a measured clear-view gate")
        parameters = dict(self.key_parameters)
        missing = _CONTINUATION_PARAMETERS - parameters.keys()
        reserved = _OWNED_CAPTURE_PARAMETERS & parameters.keys()
        if missing or reserved:
            raise ValueError(
                f"key parameters missing {sorted(missing)} or override "
                f"session-owned {sorted(reserved)}")
        self.key_parameters = parameters

    def _require_decision(self, runner, decision: SessionDecision,
                          actions: frozenset[str]) -> None:
        if (runner is not self.live.opened.runner or
                not isinstance(decision, SessionDecision) or
                decision.action not in actions or
                runner.current_decision() != decision):
            raise ValueError("key planning handler has another session or decision")

    def capture_and_preflight(self, runner, decision: SessionDecision) -> None:
        """Acquire a new key frame and plan against the latest socket pose."""
        self._require_decision(
            runner, decision,
            frozenset({"capture_fresh_key", "reobserve_key_and_preflight"}))
        with timed("key.clear_view", phase="key", kind="motion"):
            self.live.clear_view.before_key_capture()
        # The first attempt already uses the socket measured at session start.
        # Every later physical attempt replaces it with a new measurement in
        # the same clear view. Repose/reorientation observations deliberately
        # keep the active attempt's socket pose until that attempt is complete.
        if (decision.action == "capture_fresh_key" and
                getattr(runner, "_capture_id", None) is not None):
            slot = runner.socket_refresh_index
            root = (Path(runner.output_dir) / "socket_measurements" /
                    f"{slot:04d}")
            with timed("socket.attempt_refresh", phase="socket", kind="camera",
                       index=slot):
                started = self.live.cameras.refresh_socket(
                    capture_root=root / "raw_captures",
                    evidence_dir=root / "evidence")
            launch = self.live.cameras.launch
            validate_session_camera_calibration(
                started.calibration,
                intrinsics_undist={
                    serial: row["K_undist"]
                    for serial, row in launch.intrinsics_full.items()},
                extrinsics_full=launch.extrinsics_full,
                calibrated_camera_ids=set(launch.camera_ids), c2r=launch.c2r)
            runner.refresh_socket_calibration(
                started.calibration, evidence_dir=started.evidence_dir)
        launch = self.live.cameras.launch

        def measured_clear_exposure(observation):
            state = self.state_for_observation(observation)
            return self.live.clear_view.verify_state(
                state, phase="key_exposure", require_fresh=False)

        while True:
            capture_id = self.capture_id_factory()
            try:
                prepared = prepare_next_live_key(
                    runner=runner,
                    init_orchestrator=self.live.cameras.init_orchestrator,
                    acquisition_metadata_for_request=(
                        self.live.cameras.acquisition_metadata_for_request),
                    state_for_observation=measured_clear_exposure,
                    capture_root=launch.capture_root,
                    key_evidence_dir=(runner.output_dir / "key_captures" / capture_id),
                    capture_id=capture_id,
                    calibrated_camera_ids=set(launch.camera_ids),
                    intrinsics_full=launch.intrinsics_full,
                    extrinsics_full=launch.extrinsics_full,
                    image_hw=launch.image_hw,
                    key_prompt=self.key_prompt, view_limits=launch.view_limits,
                    planner=self.planner, limits=self.limits,
                    capture_initial_visual=lambda: capture_snapshot_checkpoint_frames(
                        self.live, phase="initial_tabletop",
                        timeout_s=float(self.key_parameters["capture_timeout_s"]),
                        retain_original=False),
                    before_pose_admission=self.before_pose_admission,
                    before_preflight=self.before_preflight,
                    on_observation=self.on_observed,
                    **dict(self.key_parameters))
                break
            except RecaptureKeyAfterCampaignPlacement:
                # The existing reset primitive ended at the commissioned
                # clear-view pose.  Re-run stock key perception so neither
                # tracking nor insertion planning uses the pre-motion pose.
                continue
        self.latest = prepared
        if self.on_prepared is not None:
            # Post-planning callbacks may join work launched at the accepted
            # observation boundary. They still run before pickup can be
            # selected by the action loop.
            self.on_prepared(prepared)

    def continue_same_capture(self, runner, decision: SessionDecision) -> None:
        """Exhaust a pilot prefix without incorrectly reacquiring the key."""
        self._require_decision(
            runner, decision, frozenset({"continue_candidate_preflight"}))
        if self.latest is None:
            raise ValueError("same-capture continuation has no saved key/state")
        previous = self.latest
        parameters = self.key_parameters
        state = previous.state
        options = parameters.get("planning_options")
        if self.before_preflight is not None:
            self.before_preflight()
        with timed("key.candidate_preflight", phase="planning", kind="planning",
                   continued=True):
            result = runner.preflight_next_key(
                planner=self.planner,
                key_observation=previous.observation,
                key_evidence_dir=previous.key_evidence_dir,
                live_start_q=state.full_q.copy(),
                start_q_acquisition_timestamp_s=state.sample_timestamp_s,
                measured_start_state=state,
                measured_state_limits={
                    key: parameters[key] for key in (
                        "max_arm_hand_skew_s", "max_hand_command_error_raw",
                        "max_arm_velocity_rad_s")},
                max_key_state_skew_s=parameters["max_key_state_skew_s"],
                limits=self.limits,
                max_pose_error_deg=parameters["max_pose_error_deg"],
                axial_waypoint_step_m=parameters["axial_waypoint_step_m"],
                max_candidate_attempts=None,
                **({} if options is None else dict(options)))
        self.latest = PreparedLiveKeyTrial(
            previous.observation, state, result, previous.key_evidence_dir)

    def handlers(self) -> dict[str, ActionHandler]:
        return {
            "capture_fresh_key": self.capture_and_preflight,
            "reobserve_key_and_preflight": self.capture_and_preflight,
            "continue_candidate_preflight": self.continue_same_capture,
        }
