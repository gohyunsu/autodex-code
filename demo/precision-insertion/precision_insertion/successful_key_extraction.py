"""Remove a successfully inserted cylindrical key and reset the workspace.

The normal insertion grasp cannot be pushed from the 20 mm verification pose
to the bottom of the socket: the Robotiq fingers meet the rim.  After release
the key may also settle deeper than the released wrist pose.  The live reset
therefore waits until task success and clear view, plans a new radial grasp on
the exposed upper key, withdraws along the measured socket axis, carries the
key above its original tabletop XY, drops it, and returns to clear view.

Only a lightweight attempt/release binding is made before insertion.  The
radial plan is deliberately created after success, so reset availability can
never prevent the insertion trial itself.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
import copy

import numpy as np

from autodex.utils.robot_config import FR3_CLEAR_VIEW, XARM_CLEAR_VIEW
from autodex.utils.conversion import se32cart

from .assets import AssetPaths
from .axis_jacobian import plan_jacobian_axis_stroke
from .corrected_hold_recovery import _executed_xy, _source_archive
from .end_effector import end_effector_spec
from .franka_completion_checked import is_demo_completion_checked_executor
from .geometry import validate_se3
from .guarded_axial_handoff import verify_guarded_axial_handoff
from .held_reverse_route import plan_held_reverse_route
from .path_audit import PathAuditLimits
from .socket_release import verify_socket_release_plan
from .socket_release import _check_path
from .timing_profile import timed
from .trial_preflight import admitted_key_pose_robot


SCHEMA = "precision_insertion_successful_key_extraction_plan_v1"
EXECUTION_SCHEMA = "precision_insertion_successful_key_extraction_execution_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_new(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _ref(path: Path) -> dict:
    source = Path(path).expanduser().resolve()
    return {"path": str(source), "sha256": _sha(source)}


def _trajectory_source_refs(source: dict) -> dict:
    return {
        "report": {"path": source["report"],
                   "sha256": source["report_sha256"]},
        "trajectory": {"path": source["trajectory"],
                       "sha256": source["trajectory_sha256"]},
    }


def _finite_path(value, name: str, full_dof: int) -> np.ndarray:
    path = np.asarray(value, dtype=np.float64)
    if (path.ndim != 2 or path.shape[1] != full_dof or len(path) < 2 or
            not np.isfinite(path).all()):
        raise ValueError(f"{name} is not a finite full-DOF path")
    return path.copy()


def plan_successful_key_extraction(
    *, runner, planner, release_plan_path: Path, limits: PathAuditLimits,
    arm_velocity_rad_s: float, traj_dt_s: float, output_dir: Path,
) -> Path:
    """Create one attempt-bound extraction plan before the insertion stroke."""
    attempt = runner.active_attempt
    if (attempt is None or runner._attempt_dir is None or
            runner._preflight is None or runner.mode.family != "cylinder"):
        raise ValueError("successful extraction needs an active cylinder attempt")
    release_path = Path(release_plan_path).expanduser().resolve()
    release, release_paths = verify_socket_release_plan(release_path)
    if (release["attempt_id"] != attempt.attempt_id or
            release["candidate_id"] != attempt.candidate_id or
            release["session_calibration_sha256"] != runner.session_sha256):
        raise ValueError("extraction release plan belongs to another attempt")

    handoff_path = Path(release["handoff"]["path"]).resolve()
    if _sha(handoff_path) != release["handoff"]["sha256"]:
        raise ValueError("extraction axial handoff changed")
    handoff = verify_guarded_axial_handoff(handoff_path)
    archive_path = Path(handoff["trajectory_archive_path"]).resolve()
    if _sha(archive_path) != handoff["trajectory_archive_sha256"]:
        raise ValueError("extraction axial source changed")
    with np.load(archive_path, allow_pickle=False) as archive:
        axial = np.asarray(archive["axial"], dtype=np.float64).copy()

    spec = end_effector_spec(release["end_effector"])
    axial = _finite_path(axial, "held axial source", spec.full_dof)
    opening = _finite_path(
        release_paths["opening"], "socket opening", spec.full_dof)
    axial_exit = _finite_path(
        release_paths["axial_exit"], "open axial exit", spec.full_dof)
    retract = _finite_path(
        release_paths["retract"], "open clear-view retract", spec.full_dof)

    # These open-hand paths were checked with the 20 mm inserted key in the
    # frozen world during ordinary release planning. Time reversal preserves
    # the same sampled configurations and collision result.
    approach_clear_to_preinsert = retract[::-1].copy()
    approach_preinsert_to_depth = axial_exit[::-1].copy()
    inserted_key = validate_se3(
        release["inserted_key_pose_robot"], name="inserted key pose")

    # After the fingers open, the cylindrical key is free to settle from the
    # 20 mm verification pose to the CAD socket bottom.  Reversing only the
    # release path would therefore close the jaws above the object.  Preplan
    # the missing open-hand socket-axis segment and regrasp at the seated pose.
    geometry_path = AssetPaths(runner.shared_root, runner.mode).task_geometry
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    seated_depth = float(geometry["nominal_insertion_depth_m"])
    verification_depth = float(geometry["verification_insertion_depth_m"])
    settling_travel = seated_depth - verification_depth
    if settling_travel <= 0:
        raise ValueError("successful extraction needs a deeper CAD seated pose")
    postlift = json.loads(
        Path(handoff["postlift_report_path"]).read_text(encoding="utf-8"))
    insertion_axis = np.asarray(
        postlift["targets"]["insertion_axis_robot"], dtype=np.float64)
    verification_open = approach_preinsert_to_depth[-1].copy()
    verification_wrist = validate_se3(
        planner.fk_wrist(verification_open), name="verification open wrist FK")
    seated_wrist = verification_wrist.copy()
    seated_wrist[:3, 3] += settling_travel * insertion_axis
    seated_query = plan_jacobian_axis_stroke(
        planner, verification_open, verification_wrist, seated_wrist,
        axis_robot=insertion_axis,
        scene_cfg=runner.calibration.collision_scene,
        expected_travel_m=settling_travel, step_m=.001)
    if not seated_query.success or seated_query.trajectory is None:
        raise ValueError(
            "open hand has no socket-axis path to the CAD seated regrasp pose")
    approach_verification_to_seated = _finite_path(
        seated_query.trajectory, "open seated-key approach", spec.full_dof)
    arm_dof = spec.arm_dof
    approach_verification_to_seated[:, arm_dof:] = spec.open_q
    if not np.allclose(approach_verification_to_seated[0], verification_open,
                       atol=1e-4, rtol=0):
        raise ValueError("seated-key approach does not join verification depth")

    seated_key = inserted_key.copy()
    seated_key[:3, 3] += settling_travel * insertion_axis
    seated_scene = copy.deepcopy(runner.calibration.collision_scene)
    seated_scene["mesh"]["target"] = {
        "file_path": release["inserted_key_mesh"]["path"],
        "pose": se32cart(seated_key).tolist(),
    }
    seated_approach_check = _check_path(
        planner, seated_scene, approach_verification_to_seated)
    if not seated_approach_check["all_feasible"]:
        raise ValueError("open hand intersects the seated key/socket approach")

    held_q = axial[-1, arm_dof:].copy()
    closing = np.repeat(
        approach_verification_to_seated[-1][None], len(opening), axis=0)
    for index, fraction in enumerate(np.linspace(0., 1., len(closing))):
        closing[index, arm_dof:] = (
            (1. - fraction) * spec.open_q + fraction * held_q)
    held_seated_withdrawal = approach_verification_to_seated[::-1].copy()
    held_seated_withdrawal[:, arm_dof:] = held_q
    held_axial_withdrawal = axial[::-1].copy()
    if (not np.allclose(approach_clear_to_preinsert[-1],
                        approach_preinsert_to_depth[0], atol=1e-8, rtol=0) or
            not np.allclose(approach_preinsert_to_depth[-1],
                            approach_verification_to_seated[0],
                            atol=1e-4, rtol=0) or
            not np.allclose(approach_verification_to_seated[-1], closing[0],
                            atol=1e-8, rtol=0) or
            not np.allclose(closing[-1], held_seated_withdrawal[0],
                            atol=1e-8, rtol=0) or
            not np.allclose(held_seated_withdrawal[-1],
                            held_axial_withdrawal[0], atol=1e-4, rtol=0)):
        raise ValueError("release paths do not form a seated extraction corridor")

    wrist_depth = validate_se3(
        planner.fk_wrist(axial[-1]), name="inserted-depth wrist FK")
    wrist_preinsert = validate_se3(
        planner.fk_wrist(axial[0]), name="preinsert wrist FK")
    key_to_wrist = np.linalg.inv(inserted_key) @ wrist_depth
    key_at_preinsert = validate_se3(
        wrist_preinsert @ np.linalg.inv(key_to_wrist),
        name="withdrawn key pose")

    folder = Path(runner._attempt_dir).resolve()
    xy, xy_sources = _executed_xy(folder, attempt.attempt_id)
    lift_report = Path(runner._measured_lift_report_path).resolve()
    transfer_report = Path(runner._postlift_report_path).resolve()
    lift, lift_source = _source_archive(
        lift_report, "lift", attempt.attempt_id)
    transfer, transfer_source = _source_archive(
        transfer_report, "transfer", attempt.attempt_id)
    reverse = plan_held_reverse_route(
        planner=planner, trial_scene=runner._preflight.trial_scene,
        shared_root=runner.shared_root, mode=runner.mode,
        calibration=runner.calibration, current_q=axial[0],
        current_key_pose_robot=key_at_preinsert,
        original_key_pose_robot=admitted_key_pose_robot(runner._preflight),
        executed_xy_trajectories=xy,
        executed_transfer_trajectory=transfer,
        executed_lift_trajectory=lift, limits=limits,
        arm_velocity_rad_s=arm_velocity_rad_s, traj_dt_s=traj_dt_s)
    held_return = _finite_path(
        reverse.held_trajectory, "held tabletop return", spec.full_dof)
    open_retract = _finite_path(
        reverse.clear_view_trajectory, "tabletop clear-view retract",
        spec.full_dof)
    if (not np.allclose(held_axial_withdrawal[-1], held_return[0],
                        atol=1e-8, rtol=0) or
            not np.allclose(held_return[-1, :arm_dof], open_retract[0, :arm_dof],
                            atol=1e-4, rtol=0) or
            not np.allclose(open_retract[-1, :arm_dof],
                            XARM_CLEAR_VIEW if spec.robot_arm == "xarm" else FR3_CLEAR_VIEW,
                            atol=1e-3, rtol=0)):
        raise ValueError("held extraction return does not join the release route")

    output = Path(output_dir).expanduser().resolve()
    if output.parent != folder:
        raise ValueError("extraction plan must be stored under this attempt")
    output.mkdir(exist_ok=False)
    paths_file = output / "paths.npz"
    names = (
        "approach_clear_to_preinsert", "approach_preinsert_to_depth",
        "approach_verification_to_seated", "closing",
        "held_seated_withdrawal", "held_axial_withdrawal",
        "held_return_to_table", "open_retract_to_clear")
    arrays = {
        "approach_clear_to_preinsert": approach_clear_to_preinsert,
        "approach_preinsert_to_depth": approach_preinsert_to_depth,
        "approach_verification_to_seated": approach_verification_to_seated,
        "closing": closing,
        "held_seated_withdrawal": held_seated_withdrawal,
        "held_axial_withdrawal": held_axial_withdrawal,
        "held_return_to_table": held_return,
        "open_retract_to_clear": open_retract,
    }
    np.savez_compressed(paths_file, **arrays)
    report = {
        "schema": SCHEMA,
        "attempt_id": attempt.attempt_id,
        "candidate_id": attempt.candidate_id,
        "end_effector": spec.name,
        "session_calibration_sha256": runner.session_sha256,
        "sources": {
            "release_plan": _ref(release_path),
            "axial_handoff": _ref(handoff_path),
            "axial_archive": _ref(archive_path),
            "xy": [_trajectory_source_refs(item) for item in xy_sources],
            "transfer": _trajectory_source_refs(transfer_source),
            "lift": _trajectory_source_refs(lift_source),
        },
        "inserted_key_pose_robot": inserted_key.tolist(),
        "seated_key_pose_robot": seated_key.tolist(),
        "settling_travel_m": settling_travel,
        "tabletop_release_key_pose_robot": (
            reverse.release_key_pose_robot.tolist()),
        "paths": _ref(paths_file),
        "sample_counts": {name: len(arrays[name]) for name in names},
        "sampled_geometry": reverse.sampled_geometry,
        "seated_approach_check": seated_approach_check,
        "sequence": list(names),
        "scope": "attempt_bound_preplanned_reverse_paths_not_physical_extraction",
        "robot_ready": False,
    }
    report_path = output / "report.json"
    _write_new(report_path, report)
    return report_path


def verify_successful_key_extraction_plan(
    report_path: Path,
) -> tuple[dict, dict[str, np.ndarray]]:
    source = Path(report_path).expanduser().resolve()
    report = json.loads(source.read_text(encoding="utf-8"))
    expected_names = (
        "approach_clear_to_preinsert", "approach_preinsert_to_depth",
        "approach_verification_to_seated", "closing",
        "held_seated_withdrawal", "held_axial_withdrawal",
        "held_return_to_table", "open_retract_to_clear")
    if (report.get("schema") != SCHEMA or
            report.get("sequence") != list(expected_names) or
            report.get("scope") !=
            "attempt_bound_preplanned_reverse_paths_not_physical_extraction" or
            report.get("robot_ready") is not False):
        raise ValueError("invalid successful-key extraction plan")
    def verify_refs(value) -> None:
        if isinstance(value, dict) and set(value) == {"path", "sha256"}:
            path = Path(value["path"])
            if not path.is_file() or _sha(path) != value["sha256"]:
                raise ValueError("successful-key extraction source changed")
        elif isinstance(value, dict):
            for child in value.values():
                verify_refs(child)
        elif isinstance(value, list):
            for child in value:
                verify_refs(child)
        else:
            raise ValueError("invalid successful-key extraction source reference")

    verify_refs(report["sources"])
    paths_ref = report["paths"]
    archive = Path(paths_ref["path"])
    if (archive.parent != source.parent or _sha(archive) != paths_ref["sha256"]):
        raise ValueError("successful-key extraction archive changed")
    spec = end_effector_spec(report["end_effector"])
    with np.load(archive, allow_pickle=False) as saved:
        if set(saved.files) != set(expected_names):
            raise ValueError("successful-key extraction archive is incomplete")
        paths = {name: _finite_path(saved[name], name, spec.full_dof)
                 for name in expected_names}
    for name in expected_names:
        if len(paths[name]) != report["sample_counts"][name]:
            raise ValueError("successful-key extraction sample count changed")
    if (not np.allclose(paths["approach_clear_to_preinsert"][-1],
                        paths["approach_preinsert_to_depth"][0],
                        atol=1e-8, rtol=0) or
            not np.allclose(paths["approach_preinsert_to_depth"][-1],
                            paths["approach_verification_to_seated"][0],
                            atol=1e-4, rtol=0) or
            not np.allclose(paths["approach_verification_to_seated"][-1],
                            paths["closing"][0], atol=1e-8, rtol=0) or
            not np.allclose(paths["closing"][-1],
                            paths["held_seated_withdrawal"][0],
                            atol=1e-8, rtol=0) or
            not np.allclose(paths["held_seated_withdrawal"][-1],
                            paths["held_axial_withdrawal"][0],
                            atol=1e-4, rtol=0) or
            not np.allclose(paths["held_axial_withdrawal"][-1],
                            paths["held_return_to_table"][0],
                            atol=1e-8, rtol=0) or
            not np.allclose(paths["held_return_to_table"][-1, :spec.arm_dof],
                            paths["open_retract_to_clear"][0, :spec.arm_dof],
                            atol=1e-4, rtol=0) or
            not np.allclose(paths["open_retract_to_clear"][-1, :spec.arm_dof],
                            XARM_CLEAR_VIEW if spec.robot_arm == "xarm" else FR3_CLEAR_VIEW, atol=1e-3, rtol=0)):
        raise ValueError("successful-key extraction path joins changed")
    return report, paths


@dataclass(frozen=True)
class _PreparedExtraction:
    attempt_id: str
    release_plan_path: Path
    release_plan_sha256: str
    binding_path: Path


class StockSuccessfulKeyExtraction:
    """One-use post-success extractor sharing the session FR3 executor."""

    def __init__(self, *, executor, planner, read_state,
                 path_limits: PathAuditLimits,
                 drop_bottom_clearance_m: float = .020,
                 withdrawal_travel_m: float = .100):
        if not is_demo_completion_checked_executor(executor):
            raise TypeError("successful extraction needs the session FR3 executor")
        self.executor = executor
        self.planner = planner
        self.read_state = read_state
        self.path_limits = path_limits
        self.drop_bottom_clearance_m = float(drop_bottom_clearance_m)
        self.withdrawal_travel_m = float(withdrawal_travel_m)
        if (not math.isfinite(self.drop_bottom_clearance_m) or
                self.drop_bottom_clearance_m <= 0):
            raise ValueError("extraction drop clearance must be positive")
        if (not math.isfinite(self.withdrawal_travel_m) or
                self.withdrawal_travel_m <= 0):
            raise ValueError("extraction withdrawal travel must be positive")
        self._prepared: _PreparedExtraction | None = None

    def prepare(self, *, runner, release_plan_path: Path,
                revision: int = 0) -> Path:
        """Bind reset to this attempt without planning through the socket."""
        attempt = runner.active_attempt
        if attempt is None or runner._attempt_dir is None:
            raise ValueError("successful extraction needs an active attempt")
        release_path = Path(release_plan_path).expanduser().resolve()
        release, _paths = verify_socket_release_plan(release_path)
        if (release["attempt_id"] != attempt.attempt_id or
                release["candidate_id"] != attempt.candidate_id or
                release["session_calibration_sha256"] != runner.session_sha256):
            raise ValueError("extraction release plan belongs to another attempt")
        if type(revision) is not int or revision < 0:
            raise ValueError("extraction preparation revision must be nonnegative")
        binding_name = ("successful_key_extraction_deferred.json"
                        if revision == 0 else
                        f"successful_key_extraction_deferred_{revision:03d}.json")
        binding_path = Path(runner._attempt_dir) / binding_name
        _write_new(binding_path, {
            "schema": "precision_insertion_deferred_radial_extraction_v1",
            "attempt_id": attempt.attempt_id,
            "candidate_id": attempt.candidate_id,
            "release_plan": _ref(release_path),
            "planning_stage": "after_successful_release_and_clear_view",
            "scope": "attempt_binding_only_no_motion_no_extraction_plan",
        })
        self._prepared = _PreparedExtraction(
            attempt.attempt_id, release_path, _sha(release_path), binding_path)
        return binding_path

    def execute(self, *, live, runner, result) -> Path:
        attempt = runner.active_attempt
        if (attempt is None or result.status != "success" or
                result.decision.action != "session_success" or
                self._prepared is None or
                self._prepared.attempt_id != attempt.attempt_id):
            raise ValueError("successful extraction needs this completed attempt")
        prepared = self._prepared
        folder = Path(runner._attempt_dir)
        # Import the standalone commissioned planner lazily.  It is kept as a
        # script so the same implementation remains available for recovering
        # an already seated key outside a live session.
        from recover_seated_successful_insertion import _plan

        with timed("trial.extraction.radial_plan", phase="trial",
                   kind="planning", attempt_id=attempt.attempt_id):
            report_path, paths = _plan(
                folder, withdrawal_travel_m=self.withdrawal_travel_m,
                planner=self.planner,
                drop_bottom_clearance_m=self.drop_bottom_clearance_m)
        report_sha256 = _sha(report_path)
        output = report_path.parent / "execution.json"
        started = report_path.parent / "execution_started.json"
        if output.exists() or started.exists():
            raise FileExistsError("successful extraction already started")
        _write_new(started, {
            "schema": "precision_insertion_successful_key_extraction_started_v1",
            "attempt_id": attempt.attempt_id,
            "plan": {"path": str(report_path), "sha256": report_sha256},
            "deferred_binding": _ref(prepared.binding_path),
            "started_at_s": time.time(),
        })
        evidence = []
        phase = "verify_clear_view"
        try:
            live.clear_view.verify_state(
                self.read_state(), phase="before_successful_extraction")
            self.executor._holding_object = False

            def follow(name: str, *, hand_q: float | None = None,
                       reverse: bool = False,
                       speed: float = 1.0) -> None:
                command = np.asarray(paths[name], dtype=np.float64).copy()
                if reverse:
                    command = command[::-1].copy()
                arm_dof = int(getattr(
                    self.executor, "arm_dof", command.shape[1] - 1))
                if hand_q is not None:
                    command[:, arm_dof] = float(hand_q)
                hand = np.asarray([
                    self.executor._convert(row[arm_dof:]) for row in command])
                # Empty-hand moves run at the normal stock rate.  Held moves
                # inherit the configured object cap (0.8 in the current rig)
                # from CompletionCheckedFrankaExecutor.
                self.executor._follow(
                    command[:, :arm_dof], hand_traj=hand, speed=speed)

            phase = "pickup_exposed_key"
            with timed("trial.extraction.pickup_exposed_key", phase="trial",
                       kind="motion", attempt_id=attempt.attempt_id):
                # The long radial approach cannot track the planner's 1.0x
                # reference on this rig: the max-lead clamp turns that request
                # into a 1--4 waypoint/s crawl and the 425-point path times out.
                # At 0.2x the measured arm follows 15--20 waypoint/s and reaches
                # the same collision-checked endpoint in about 36 seconds.
                follow("pickup_approach", speed=.20)
            phase = "close_on_exposed_key"
            with timed("trial.extraction.close", phase="trial", kind="motion",
                       attempt_id=attempt.attempt_id):
                if bool(getattr(self.executor, "_is_parallel_gripper", False)):
                    grasp_q = np.asarray(
                        self.executor._close_parallel_gripper(),
                        dtype=np.float64)
                else:
                    raise RuntimeError(
                        "radial seated-key reset currently needs Robotiq")
                grasp_state = dict(getattr(
                    self.executor, "_last_parallel_grasp_state", None) or {})
                evidence.append({"name": "regrasp_terminal_state",
                                 "hand_q": grasp_q.tolist(),
                                 "robotiq_state": grasp_state,
                                 "timestamp_s": time.time()})
                if int(grasp_state.get("object_state", -1)) != 2:
                    phase = "empty_close_return_to_clear"
                    self.executor._holding_object = False
                    self.executor.release(None, open_to_init=True)
                    follow("pickup_approach", hand_q=0.0, reverse=True,
                           speed=.20)
                    final = live.clear_view.verify_state(
                        self.read_state(),
                        phase="successful_extraction_empty_clear_view")
                    stopped = self.executor.stop_and_acknowledge()
                    record = {
                        "schema": EXECUTION_SCHEMA,
                        "attempt_id": attempt.attempt_id,
                        "candidate_id": attempt.candidate_id,
                        "session_calibration_sha256": runner.session_sha256,
                        "status": "seated_key_not_found_left_for_fresh_perception",
                        "plan": {"path": str(report_path),
                                 "sha256": report_sha256},
                        "evidence": evidence,
                        "final_state": final.to_record(),
                        "stop_acknowledgement": stopped,
                        "completed_at_s": time.time(),
                        "scope": (
                            "no_seated_contact_not_a_task_label_next_trial_"
                            "must_freshly_perceive_and_place_key"),
                    }
                    _write_new(output, record)
                    self._prepared = None
                    return output
                self.executor._holding_object = True
            phase = "withdraw_key"
            with timed("trial.extraction.socket_axis_withdraw", phase="trial",
                       kind="motion", attempt_id=attempt.attempt_id):
                # Keep the shallow exposed-key pinch loaded while it clears
                # the bore.  The commissioned 0.6x carry rate pulled this
                # 60 mm segment in 5.6 s and the smooth cylinder slipped back
                # into the socket; the same saved path at 0.2x extracted it.
                # Once clear, the ordinary held-transfer cap applies again.
                follow("axis_withdrawal", hand_q=float(grasp_q[0]),
                       speed=.20)
            phase = "return_key_to_table"
            with timed("trial.extraction.return_table", phase="trial",
                       kind="motion", attempt_id=attempt.attempt_id):
                follow("held_transfer", hand_q=float(grasp_q[0]))
            phase = "release_at_original_pose"
            with timed("trial.extraction.release_table", phase="trial",
                       kind="motion", attempt_id=attempt.attempt_id):
                self.executor.release(None, open_to_init=True)
                self.executor._holding_object = False
            phase = "clear_view"
            with timed("trial.extraction.clear_view", phase="trial",
                       kind="motion", attempt_id=attempt.attempt_id):
                follow("post_release_lift", hand_q=0.0)
                # The 50 Hz physical follower cannot track the planner's 100
                # waypoint/s empty-arm retract. Use the commissioned clear-view
                # home rate only for this final, object-free segment.
                follow("open_retract", hand_q=0.0, speed=.20)
                final = live.clear_view.verify_state(
                    self.read_state(), phase="successful_extraction_clear_view")
            stopped = self.executor.stop_and_acknowledge()
            record = {
                "schema": EXECUTION_SCHEMA,
                "attempt_id": attempt.attempt_id,
                "candidate_id": attempt.candidate_id,
                "session_calibration_sha256": runner.session_sha256,
                "status": "seated_key_extracted_dropped_at_original_xy_and_clear_view",
                "plan": {"path": str(report_path),
                         "sha256": report_sha256},
                "evidence": evidence,
                "final_state": final.to_record(),
                "stop_acknowledgement": stopped,
                "completed_at_s": time.time(),
                "scope": "measured_motion_completion_not_visual_key_landing_label",
            }
            _write_new(output, record)
            self._prepared = None
            return output
        except Exception as exc:
            try:
                stopped = self.executor.stop_and_acknowledge()
            except Exception as stop_exc:
                stopped = {"acknowledged": False, "error": str(stop_exc)}
            _write_new(report_path.parent / "execution_failure.json", {
                "attempt_id": attempt.attempt_id,
                "phase": phase,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "evidence": evidence,
                "stop_acknowledgement": stopped,
            })
            raise
